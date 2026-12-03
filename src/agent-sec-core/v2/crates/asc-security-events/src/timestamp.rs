//! ISO-8601 timestamp normalization mirroring `agent_sec_cli.utils.timestamp`.
//!
//! Byte-level output compatibility with Python is a hard requirement here: the
//! same event written by v1 and v2 must produce identical `timestamp` strings,
//! so this module reproduces `datetime.isoformat()` formatting rules rather
//! than using `chrono`'s RFC 3339 helpers.

use chrono::{
    DateTime, FixedOffset, Local, NaiveDate, NaiveDateTime, NaiveTime, SecondsFormat, TimeZone, Utc,
};

use crate::error::TimestampError;

/// How to interpret a timestamp that carries no UTC offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NaivePolicy {
    /// Interpret as local wall-clock time (v1 default for user-facing input).
    Local,
    /// Interpret as UTC.
    Utc,
    /// Refuse to guess; used at repository boundaries.
    Reject,
}

/// Formats a UTC instant exactly as Python's `datetime.isoformat()` does.
///
/// Python omits the fractional part entirely when `microsecond == 0` and
/// otherwise prints exactly six digits. `chrono`'s `SecondsFormat::Micros`
/// always prints six, and `AutoSi` may print three, so neither matches on its
/// own.
#[must_use]
pub fn format_utc_iso(value: DateTime<Utc>) -> String {
    let format = if value.timestamp_subsec_micros() == 0 {
        SecondsFormat::Secs
    } else {
        SecondsFormat::Micros
    };
    value.to_rfc3339_opts(format, false)
}

/// Returns the current time formatted like v1's `_now_iso()`.
#[must_use]
pub fn now_iso() -> String {
    format_utc_iso(Utc::now())
}

/// Parses the Issue #7902 compatibility subset of v1's
/// `datetime.fromisoformat` (Python 3.11) spellings.
///
/// Supported: RFC 3339 timestamps (including the lowercase `t` and `z`
/// separators the previous fast path accepted), a bare date resolving to
/// midnight (extended `2026-01-02` or basic `20260102`), the space date-time
/// separator, second omission, compact (`+0800`) and hours-only (`+08`)
/// offsets, a comma fractional separator, and the basic `20260102T030405`
/// layout. Components must use the exact widths Python requires and input must
/// be ASCII. The wider grammar Python also accepts (week dates, hour-only
/// times, offset seconds, arbitrary separators) stays out of scope and is
/// rejected rather than guessed at. Leap seconds are rejected on every date,
/// matching v1's `datetime.fromisoformat`: the lexer admits only seconds
/// `00`–`59`.
///
/// # Errors
///
/// Returns [`TimestampError::InvalidFormat`] when the value is not a supported
/// spelling, and [`TimestampError::MissingTimezone`] when it lacks an offset
/// and *naive* is [`NaivePolicy::Reject`].
pub fn parse_iso(
    value: &str,
    field_name: &str,
    naive: NaivePolicy,
) -> Result<DateTime<Utc>, TimestampError> {
    let normalized = normalize_wire_form(value);
    let (parsed, offset) =
        parse_v1_form(&normalized).ok_or_else(|| TimestampError::InvalidFormat {
            field: field_name.to_owned(),
            value: value.to_owned(),
        })?;

    if let Some(offset_seconds) = offset {
        let zone =
            FixedOffset::east_opt(offset_seconds).ok_or_else(|| TimestampError::InvalidFormat {
                field: field_name.to_owned(),
                value: value.to_owned(),
            })?;
        return zone
            .from_local_datetime(&parsed)
            .single()
            .map(|local| local.with_timezone(&Utc))
            .ok_or_else(|| TimestampError::InvalidFormat {
                field: field_name.to_owned(),
                value: value.to_owned(),
            });
    }

    match naive {
        NaivePolicy::Local => local_to_utc(parsed, field_name),
        NaivePolicy::Utc => Ok(Utc.from_utc_datetime(&parsed)),
        NaivePolicy::Reject => Err(TimestampError::MissingTimezone {
            field: field_name.to_owned(),
        }),
    }
}

/// Normalizes an ISO timestamp to a UTC-aware ISO string.
///
/// # Errors
///
/// Propagates [`parse_iso`] failures.
pub fn normalize_iso_to_utc_iso(
    value: &str,
    field_name: &str,
    naive: NaivePolicy,
) -> Result<String, TimestampError> {
    Ok(format_utc_iso(parse_iso(value, field_name, naive)?))
}

/// Converts a UTC-normalized ISO timestamp to epoch seconds.
///
/// Stricter than user-facing parsing on purpose: callers must normalize before
/// crossing the repository boundary, mirroring v1 `utc_iso_to_epoch`. Like v1,
/// the valid offset-bearing spellings `fromisoformat` accepts (compact, hours
/// only, space separated) parse here before the UTC check rejects them. Leap
/// seconds are rejected like every other v1 parser.
///
/// # Errors
///
/// Returns [`TimestampError::MissingTimezone`] for offset-less input,
/// [`TimestampError::NotUtc`] when the offset is not zero, and
/// [`TimestampError::InvalidFormat`] for unparsable input.
pub fn utc_iso_to_epoch(value: &str, field_name: &str) -> Result<f64, TimestampError> {
    let normalized = normalize_wire_form(value);
    let Some((parsed, offset)) = parse_v1_form(&normalized) else {
        return Err(TimestampError::InvalidFormat {
            field: field_name.to_owned(),
            value: value.to_owned(),
        });
    };
    let Some(offset_seconds) = offset else {
        return Err(TimestampError::MissingTimezone {
            field: field_name.to_owned(),
        });
    };

    if offset_seconds != 0 {
        return Err(TimestampError::NotUtc {
            field: field_name.to_owned(),
        });
    }

    let utc = Utc.from_utc_datetime(&parsed);
    let subsec = f64::from(utc.timestamp_subsec_micros()) / 1_000_000.0;
    #[allow(clippy::cast_precision_loss)] // Epoch seconds fit f64 exactly well past year 3000.
    let seconds = utc.timestamp() as f64;
    Ok(seconds + subsec)
}

/// Converts epoch seconds to a UTC-aware ISO timestamp (v1 `epoch_to_utc_iso`).
///
/// # Errors
///
/// Returns [`TimestampError::InvalidEpoch`] when the value is not representable.
pub fn epoch_to_utc_iso(epoch: f64) -> Result<String, TimestampError> {
    // Largest magnitude that survives the f64 -> i64 conversion below; using a
    // literal avoids an `i64 as f64` cast that would itself lose precision.
    const MICROS_LIMIT: f64 = 9.223_372_036_854_775e18;

    let micros = (epoch * 1_000_000.0).round();
    if !micros.is_finite() || micros.abs() > MICROS_LIMIT {
        return Err(TimestampError::InvalidEpoch { epoch });
    }

    #[allow(clippy::cast_possible_truncation)] // Range-checked immediately above.
    let micros_i64 = micros as i64;
    DateTime::from_timestamp_micros(micros_i64)
        .map(format_utc_iso)
        .ok_or(TimestampError::InvalidEpoch { epoch })
}

fn local_to_utc(value: NaiveDateTime, field_name: &str) -> Result<DateTime<Utc>, TimestampError> {
    // `astimezone()` on a naive datetime resolves ambiguity toward the first
    // (earlier) offset, which matches `earliest()` here.
    Local
        .from_local_datetime(&value)
        .earliest()
        .map(|local| local.with_timezone(&Utc))
        .ok_or_else(|| TimestampError::InvalidFormat {
            field: field_name.to_owned(),
            value: value.to_string(),
        })
}

/// Parses the strict Issue #7902 compatibility subset accepted by [`parse_iso`].
///
/// Returns the naive wall-clock time and, when the value carries an offset, the
/// offset in seconds east of UTC. `None` means the value is not a supported
/// spelling.
///
/// Chrono's numeric format items treat their width as a maximum, not an exact
/// length, so feeding the value to permissive patterns would also accept
/// malformed forms such as a seven-digit basic date (`2026012T030405Z`), a
/// five-digit basic time (`20260102T03045Z`), or a dangling offset colon
/// (`+00:`). Validating widths and offsets lexically here keeps the
/// malformed-input contract unchanged before any chrono parsing happens.
///
/// The lexer slices `str` at fixed byte offsets, so it rejects non-ASCII input
/// up front: no supported spelling contains a multi-byte character, and a
/// character boundary inside a component would otherwise panic.
fn parse_v1_form(value: &str) -> Option<(NaiveDateTime, Option<i32>)> {
    if !value.is_ascii() {
        return None;
    }
    let (datetime_part, offset_part) = split_offset(value);
    let naive = parse_datetime_part(datetime_part)?;
    let offset = match offset_part {
        Some(text) => Some(parse_offset_seconds(text)?),
        None => None,
    };
    Some((naive, offset))
}

/// Splits a normalized value at its trailing UTC offset.
///
/// An offset sign can only appear after the date-time separator, so searching
/// past the first `T`, lowercase `t` or space avoids the dashes inside an
/// extended date. The returned `None` offset means the value carries no offset.
///
/// Only the ASCII `+`/`-` signs are recognized; chrono's RFC 3339 path also
/// accepted U+2212 MINUS SIGN, which is outside RFC 3339 and is rejected here
/// deliberately.
fn split_offset(value: &str) -> (&str, Option<&str>) {
    let Some(separator) = value.find(['T', 't', ' ']) else {
        return (value, None);
    };
    let after = separator + 1;
    match value[after..].rfind(['+', '-']) {
        Some(relative) => {
            let index = after + relative;
            (&value[..index], Some(&value[index..]))
        }
        None => (value, None),
    }
}

/// Parses a signed offset lexeme, accepting only `HH`, `HHMM` and `HH:MM`.
///
/// A colon must be followed by exactly two minute digits, so a dangling
/// `+00:` is rejected rather than read as zero minutes.
fn parse_offset_seconds(text: &str) -> Option<i32> {
    let sign = match text.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let body = &text[1..];
    let (hours, minutes) = match body.len() {
        2 => (parse_two_digits(body)?, 0),
        4 => (
            parse_two_digits(&body[0..2])?,
            parse_two_digits(&body[2..4])?,
        ),
        5 if body.as_bytes()[2] == b':' => (
            parse_two_digits(&body[0..2])?,
            parse_two_digits(&body[3..5])?,
        ),
        _ => return None,
    };
    if hours > 23 || minutes > 59 {
        return None;
    }
    Some(sign * (i32::from(hours) * 3600 + i32::from(minutes) * 60))
}

/// Parses the date and optional time, requiring exact component widths.
///
/// Accepts an extended date (`YYYY-MM-DD`) or a basic one (`YYYYMMDD`), then an
/// optional `T`/`t`/space followed by a time in extended (`HH:MM[:SS]`) or basic
/// (`HHMM[SS]`) form. A bare date resolves to midnight.
fn parse_datetime_part(value: &str) -> Option<NaiveDateTime> {
    let bytes = value.as_bytes();
    let (date, rest) = if bytes.len() >= 10 && bytes[4] == b'-' && bytes[7] == b'-' {
        let year = parse_four_digits(&value[0..4])?;
        // Python's `datetime` has MINYEAR = 1; chrono would otherwise accept year 0.
        if year == 0 {
            return None;
        }
        let month = u32::from(parse_two_digits(&value[5..7])?);
        let day = u32::from(parse_two_digits(&value[8..10])?);
        (NaiveDate::from_ymd_opt(year, month, day)?, &value[10..])
    } else if bytes.len() >= 8 {
        let year = parse_four_digits(&value[0..4])?;
        if year == 0 {
            return None;
        }
        let month = u32::from(parse_two_digits(&value[4..6])?);
        let day = u32::from(parse_two_digits(&value[6..8])?);
        (NaiveDate::from_ymd_opt(year, month, day)?, &value[8..])
    } else {
        return None;
    };

    if rest.is_empty() {
        return date.and_hms_opt(0, 0, 0);
    }
    let first = rest.as_bytes().first().copied();
    if first != Some(b'T') && first != Some(b't') && first != Some(b' ') {
        return None;
    }
    let time = parse_time_part(&rest[1..])?;
    Some(date.and_time(time))
}

/// Parses a time, requiring `HHMM`/`HHMMSS` or `HH:MM`/`HH:MM:SS` exactly.
fn parse_time_part(value: &str) -> Option<NaiveTime> {
    let (clock, fraction) = match value.find('.') {
        Some(index) => (&value[..index], Some(&value[index + 1..])),
        None => (value, None),
    };
    let bytes = clock.as_bytes();
    let (hours, minutes, seconds, has_seconds) = if bytes.len() == 5 && bytes[2] == b':' {
        (
            parse_two_digits(&clock[0..2])?,
            parse_two_digits(&clock[3..5])?,
            0,
            false,
        )
    } else if bytes.len() == 8 && bytes[2] == b':' && bytes[5] == b':' {
        (
            parse_two_digits(&clock[0..2])?,
            parse_two_digits(&clock[3..5])?,
            parse_two_digits(&clock[6..8])?,
            true,
        )
    } else if bytes.len() == 4 {
        (
            parse_two_digits(&clock[0..2])?,
            parse_two_digits(&clock[2..4])?,
            0,
            false,
        )
    } else if bytes.len() == 6 {
        (
            parse_two_digits(&clock[0..2])?,
            parse_two_digits(&clock[2..4])?,
            parse_two_digits(&clock[4..6])?,
            true,
        )
    } else {
        return None;
    };
    // This supported subset accepts a fraction only after seconds; Python also
    // accepts a minute-only fraction such as `03:04.123`, which stays out of
    // scope.
    if fraction.is_some() && !has_seconds {
        return None;
    }
    let nanoseconds = parse_nanoseconds(fraction)?;
    NaiveTime::from_hms_nano_opt(
        u32::from(hours),
        u32::from(minutes),
        u32::from(seconds),
        nanoseconds,
    )
}

/// Parses an optional fractional second, mirroring Python's microsecond
/// resolution: extra digits beyond six are truncated, short fractions are
/// right-padded with zeros. A bare dot with no digits is rejected.
fn parse_nanoseconds(fraction: Option<&str>) -> Option<u32> {
    let Some(fraction) = fraction else {
        return Some(0);
    };
    if fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let mut micros = 0u32;
    let mut digits = 0u32;
    for byte in fraction.bytes().take(6) {
        micros = micros * 10 + u32::from(byte - b'0');
        digits += 1;
    }
    for _ in digits..6 {
        micros *= 10;
    }
    Some(micros * 1000)
}

fn parse_two_digits(value: &str) -> Option<u8> {
    let bytes = value.as_bytes();
    if bytes.len() != 2 || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some((bytes[0] - b'0') * 10 + (bytes[1] - b'0'))
}

fn parse_four_digits(value: &str) -> Option<i32> {
    let bytes = value.as_bytes();
    if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut number = 0i32;
    for byte in bytes {
        number = number * 10 + i32::from(byte - b'0');
    }
    Some(number)
}

/// RFC 3339 spells the Zulu offset as `Z` or `z`; the lexer only understands
/// the numeric `+00:00` form, so either suffix becomes that.
fn normalize_z_suffix(value: &str) -> String {
    if let Some(stripped) = value.strip_suffix('Z').or_else(|| value.strip_suffix('z')) {
        format!("{stripped}+00:00")
    } else {
        value.to_owned()
    }
}

/// Python accepts both `Z` and a `,` fractional separator; both become
/// spellings the strict lexer above understands.
fn normalize_wire_form(value: &str) -> String {
    normalize_z_suffix(value).replace(',', ".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_microseconds_omits_fractional_part() {
        // Python: datetime(2026, 1, 2, 3, 4, 5, tzinfo=utc).isoformat()
        //         == "2026-01-02T03:04:05+00:00"
        let parsed = parse_iso("2026-01-02T03:04:05Z", "timestamp", NaivePolicy::Reject).unwrap();
        assert_eq!(format_utc_iso(parsed), "2026-01-02T03:04:05+00:00");
    }

    #[test]
    fn millisecond_input_is_padded_to_six_digits() {
        // Python keeps microsecond resolution, so ".123" round-trips as ".123000".
        let parsed = parse_iso("2026-01-02T03:04:05.123Z", "timestamp", NaivePolicy::Reject)
            .expect("millisecond precision parses");
        assert_eq!(format_utc_iso(parsed), "2026-01-02T03:04:05.123000+00:00");
    }

    #[test]
    fn offset_is_converted_to_utc() {
        let normalized = normalize_iso_to_utc_iso(
            "2026-01-02T11:04:05+08:00",
            "timestamp",
            NaivePolicy::Reject,
        )
        .unwrap();
        assert_eq!(normalized, "2026-01-02T03:04:05+00:00");
    }

    #[test]
    fn naive_input_is_rejected_under_reject_policy() {
        let err = parse_iso("2026-01-02T03:04:05", "timestamp", NaivePolicy::Reject)
            .expect_err("naive input must be rejected");
        assert!(matches!(err, TimestampError::MissingTimezone { .. }));
    }

    #[test]
    fn naive_input_is_treated_as_utc_under_utc_policy() {
        let parsed = parse_iso("2026-01-02T03:04:05", "timestamp", NaivePolicy::Utc).unwrap();
        assert_eq!(format_utc_iso(parsed), "2026-01-02T03:04:05+00:00");
    }

    #[test]
    fn invalid_input_is_reported_with_field_and_value() {
        let err = parse_iso("not-a-time", "timestamp", NaivePolicy::Local)
            .expect_err("garbage must not parse");
        match err {
            TimestampError::InvalidFormat { field, value } => {
                assert_eq!(field, "timestamp");
                assert_eq!(value, "not-a-time");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn epoch_round_trip_keeps_microseconds() {
        let iso = epoch_to_utc_iso(1_767_322_845.123_456).unwrap();
        assert_eq!(iso, "2026-01-02T03:00:45.123456+00:00");
        let epoch = utc_iso_to_epoch(&iso, "timestamp").unwrap();
        assert!((epoch - 1_767_322_845.123_456).abs() < 1e-6);
    }

    #[test]
    fn epoch_conversion_drops_fraction_when_whole_second() {
        assert_eq!(
            epoch_to_utc_iso(1_767_322_845.0).unwrap(),
            "2026-01-02T03:00:45+00:00"
        );
    }

    #[test]
    fn utc_iso_to_epoch_rejects_non_utc_offset() {
        let err = utc_iso_to_epoch("2026-01-02T03:04:05+08:00", "timestamp")
            .expect_err("non-UTC offsets must be rejected");
        assert!(matches!(err, TimestampError::NotUtc { .. }));
    }

    #[test]
    fn utc_iso_to_epoch_rejects_naive_input() {
        let err = utc_iso_to_epoch("2026-01-02T03:04:05", "timestamp")
            .expect_err("naive input must be rejected");
        assert!(matches!(err, TimestampError::MissingTimezone { .. }));
    }

    // Python-oracle cases: `datetime.fromisoformat` (Python 3.11) accepts each
    // spelling below, so v1's `parse_iso_datetime` serves it while v2 rejected
    // it with `InvalidFormat` before these patterns existed.

    #[test]
    fn date_only_input_resolves_to_midnight() {
        // datetime.fromisoformat("2026-01-02") == datetime(2026, 1, 2)
        let normalized =
            normalize_iso_to_utc_iso("2026-01-02", "timestamp", NaivePolicy::Utc).unwrap();
        assert_eq!(normalized, "2026-01-02T00:00:00+00:00");
        let err = parse_iso("2026-01-02", "timestamp", NaivePolicy::Reject)
            .expect_err("a bare date carries no offset");
        assert!(matches!(err, TimestampError::MissingTimezone { .. }));
    }

    #[test]
    fn compact_and_hours_only_offsets_are_converted() {
        for value in [
            "2026-01-02T03:04:05+08",
            "2026-01-02T03:04:05+0800",
            "2026-01-02 03:04:05+0800",
        ] {
            let normalized =
                normalize_iso_to_utc_iso(value, "timestamp", NaivePolicy::Reject).unwrap();
            assert_eq!(normalized, "2026-01-01T19:04:05+00:00", "{value}");
        }
    }

    #[test]
    fn comma_fraction_separator_parses_like_a_dot() {
        let normalized = normalize_iso_to_utc_iso(
            "2026-01-02T03:04:05,123+00:00",
            "timestamp",
            NaivePolicy::Reject,
        )
        .unwrap();
        assert_eq!(normalized, "2026-01-02T03:04:05.123000+00:00");
    }

    #[test]
    fn basic_format_input_parses_like_python() {
        assert_eq!(
            normalize_iso_to_utc_iso("20260102T030405+0800", "timestamp", NaivePolicy::Reject)
                .unwrap(),
            "2026-01-01T19:04:05+00:00"
        );
        assert_eq!(
            normalize_iso_to_utc_iso("20260102T030405Z", "timestamp", NaivePolicy::Reject).unwrap(),
            "2026-01-02T03:04:05+00:00"
        );
        assert_eq!(
            normalize_iso_to_utc_iso("20260102T0304+0800", "timestamp", NaivePolicy::Reject)
                .unwrap(),
            "2026-01-01T19:04:00+00:00"
        );
        let parsed = parse_iso("20260102", "timestamp", NaivePolicy::Utc).unwrap();
        assert_eq!(format_utc_iso(parsed), "2026-01-02T00:00:00+00:00");
    }

    #[test]
    fn utc_iso_to_epoch_accepts_v1_offset_spellings() {
        for value in [
            "2026-01-02T03:04:05+00:00",
            "2026-01-02T03:04:05+0000",
            "2026-01-02T03:04:05+00",
        ] {
            let epoch = utc_iso_to_epoch(value, "timestamp").unwrap();
            assert!((epoch - 1_767_323_045.0).abs() < 1e-6, "{value}");
        }
        // A non-zero offset in any spelling is still a NotUtc rejection.
        let err = utc_iso_to_epoch("2026-01-02T03:04:05+0800", "timestamp")
            .expect_err("non-UTC offsets must be rejected");
        assert!(matches!(err, TimestampError::NotUtc { .. }));
        // A bare date carries no offset: the boundary still refuses to guess.
        let err = utc_iso_to_epoch("2026-01-02", "timestamp")
            .expect_err("date-only input has no timezone");
        assert!(matches!(err, TimestampError::MissingTimezone { .. }));
    }

    // Regression: chrono widths are maxima, so the strict lexer must reject
    // these malformed numeric widths instead of letting them parse as valid.

    #[test]
    fn malformed_basic_numeric_widths_are_rejected() {
        for value in ["2026012T030405Z", "20260102T03045Z"] {
            let err = parse_iso(value, "ts", NaivePolicy::Reject)
                .expect_err("chrono-maxima widths must not parse");
            match err {
                TimestampError::InvalidFormat {
                    field,
                    value: reported,
                } => {
                    assert_eq!(field, "ts");
                    assert_eq!(reported, value, "original value must be preserved");
                }
                other => panic!("unexpected error for {value}: {other:?}"),
            }
            let err =
                utc_iso_to_epoch(value, "ts").expect_err("epoch path must reject the same widths");
            assert!(
                matches!(err, TimestampError::InvalidFormat { .. }),
                "{value}"
            );
        }
    }

    #[test]
    fn dangling_offset_colon_is_rejected() {
        let value = "2026-01-02T03:04:05+00:";
        let err = parse_iso(value, "ts", NaivePolicy::Reject)
            .expect_err("a dangling offset colon is not +00");
        match err {
            TimestampError::InvalidFormat {
                field,
                value: reported,
            } => {
                assert_eq!(field, "ts");
                assert_eq!(reported, value);
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let err = utc_iso_to_epoch(value, "ts").expect_err("a dangling offset colon is not +00");
        assert!(matches!(err, TimestampError::InvalidFormat { .. }));
    }

    #[test]
    fn python_range_and_fraction_rules_are_enforced() {
        // Python has MINYEAR = 1; chrono would otherwise accept year 0.
        for value in ["0000-01-02T00:00:00Z", "00000102T000000Z"] {
            let err = parse_iso(value, "ts", NaivePolicy::Reject)
                .expect_err("year 0 is out of Python's range");
            assert!(
                matches!(err, TimestampError::InvalidFormat { .. }),
                "{value}"
            );
        }
        // This subset requires seconds before a fraction; Python itself also
        // accepts a minute-only fraction, which is an intentional limitation.
        for value in ["2026-01-02T03:04.123+00:00", "20260102T0304.123+0000"] {
            let err = parse_iso(value, "ts", NaivePolicy::Reject)
                .expect_err("a fraction requires seconds");
            assert!(
                matches!(err, TimestampError::InvalidFormat { .. }),
                "{value}"
            );
        }
        // The same fraction with seconds present parses.
        assert_eq!(
            normalize_iso_to_utc_iso("2026-01-02T03:04:05.123+00:00", "ts", NaivePolicy::Reject)
                .unwrap(),
            "2026-01-02T03:04:05.123000+00:00"
        );
    }

    #[test]
    fn positive_equivalents_still_accept_complete_forms() {
        // The same shapes with complete components must keep parsing.
        assert_eq!(
            normalize_iso_to_utc_iso("2026-01-02T03:04:05+00:00", "ts", NaivePolicy::Reject)
                .unwrap(),
            "2026-01-02T03:04:05+00:00"
        );
        assert_eq!(
            normalize_iso_to_utc_iso("20260102T030405Z", "ts", NaivePolicy::Reject).unwrap(),
            "2026-01-02T03:04:05+00:00"
        );
        assert_eq!(
            normalize_iso_to_utc_iso("2026-01-02T03:04+0000", "ts", NaivePolicy::Reject).unwrap(),
            "2026-01-02T03:04:00+00:00"
        );
    }

    #[test]
    fn local_policy_resolves_bare_date() {
        let parsed = parse_iso("2026-01-02", "ts", NaivePolicy::Local)
            .expect("local policy resolves a bare date");
        let utc_midnight = Utc
            .with_ymd_and_hms(2026, 1, 2, 0, 0, 0)
            .single()
            .expect("valid UTC midnight");
        assert!((parsed.timestamp() - utc_midnight.timestamp()).abs() < 24 * 3600);
    }

    // Regression: the lexer slices `str` at fixed byte offsets, which only
    // align on character boundaries for ASCII input.

    #[test]
    fn non_ascii_input_is_rejected_without_panicking() {
        for value in [
            "123é0102",
            "2026-01-0é",
            "2026-01-02T0é0Z",
            "2026-01-02T03:04:05+0€",
        ] {
            let err = parse_iso(value, "ts", NaivePolicy::Reject)
                .expect_err("non-ASCII input must not parse");
            match err {
                TimestampError::InvalidFormat {
                    field,
                    value: reported,
                } => {
                    assert_eq!(field, "ts");
                    assert_eq!(reported, value);
                }
                other => panic!("unexpected error for {value}: {other:?}"),
            }
            let err = utc_iso_to_epoch(value, "ts")
                .expect_err("the epoch path must reject the same input");
            match err {
                TimestampError::InvalidFormat {
                    field,
                    value: reported,
                } => {
                    assert_eq!(field, "ts");
                    assert_eq!(reported, value);
                }
                other => panic!("unexpected error for {value}: {other:?}"),
            }
        }
    }

    // Regression: the previous chrono RFC 3339 path accepted the lowercase
    // designators, which RFC 3339 makes case-insensitive.

    #[test]
    fn lowercase_rfc3339_separators_still_parse() {
        for value in [
            "2026-01-02t03:04:05+00:00",
            "2026-01-02T03:04:05z",
            "2026-01-02t03:04:05z",
        ] {
            assert_eq!(
                normalize_iso_to_utc_iso(value, "ts", NaivePolicy::Reject).unwrap(),
                "2026-01-02T03:04:05+00:00",
                "{value}"
            );
            let epoch = utc_iso_to_epoch(value, "ts").unwrap();
            assert!((epoch - 1_767_323_045.0).abs() < 1e-6, "{value}");
        }
        let err = parse_iso("2026-01-02t03:04:05", "ts", NaivePolicy::Reject)
            .expect_err("a lowercase separator still carries no offset");
        assert!(matches!(err, TimestampError::MissingTimezone { .. }));
    }

    #[test]
    fn unicode_minus_offset_is_rejected() {
        // chrono's RFC 3339 path also accepted U+2212 MINUS SIGN in offsets;
        // that is outside RFC 3339 and the v1 grammar, so dropping it is
        // intentional rather than a regression.
        let value = "2026-01-02T03:04:05−08:00";
        assert!(matches!(
            parse_iso(value, "ts", NaivePolicy::Reject),
            Err(TimestampError::InvalidFormat { .. })
        ));
        assert!(matches!(
            utc_iso_to_epoch(value, "ts"),
            Err(TimestampError::InvalidFormat { .. })
        ));
    }

    // Python's `datetime.fromisoformat` rejects `:60` on every date, so v1
    // refuses these spellings. The lexer validates seconds as `00`–`59`, so a
    // leap second never reaches storage as a string v1 clients cannot parse.

    #[test]
    fn leap_second_input_is_rejected_like_python() {
        for value in [
            "2016-12-31T23:59:60Z",
            "2016-12-31T23:59:60.5Z",
            "2026-01-02T03:04:60+00:00",
            "2026-01-02 03:04:60+00:00",
            "2016-12-31T23:59:60",
        ] {
            let err = parse_iso(value, "timestamp", NaivePolicy::Reject)
                .expect_err("leap seconds must be rejected");
            assert!(
                matches!(err, TimestampError::InvalidFormat { .. }),
                "{value}"
            );
        }
        // The daemon's local-policy boundary sees the same rejection.
        let err = parse_iso("2016-12-31T23:59:60Z", "timestamp", NaivePolicy::Local)
            .expect_err("the naive policy never sees a leap second");
        assert!(matches!(err, TimestampError::InvalidFormat { .. }));
    }

    #[test]
    fn leap_seconds_do_not_reach_storage_or_the_repository_boundary() {
        let err =
            normalize_iso_to_utc_iso("2016-12-31T23:59:60Z", "timestamp", NaivePolicy::Reject)
                .expect_err("ingestion must refuse leap seconds");
        assert!(matches!(err, TimestampError::InvalidFormat { .. }));
        let err = utc_iso_to_epoch("2016-12-31T23:59:60Z", "timestamp")
            .expect_err("the repository boundary must refuse leap seconds");
        assert!(matches!(err, TimestampError::InvalidFormat { .. }));
    }
}
