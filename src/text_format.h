#pragma once

// The one text format of the distributions (#220): Name(key=value, key=value), ASCII, with
// max_digits10 digits, so a value reads back exactly. Neither side depends on the locale.

#include "libstats/common/distribution_common.h"

#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <istream>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace stats::detail {

[[nodiscard]] inline std::string writeText(
    std::string_view name, std::initializer_list<std::pair<std::string_view, double>> fields) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss.precision(std::numeric_limits<double>::max_digits10);
    oss << name << '(';
    const char* separator = "";
    for (const auto& [key, value] : fields) {
        oss << separator << key << '=' << value;
        separator = ", ";
    }
    oss << ')';
    return oss.str();
}

[[nodiscard]] inline std::string_view trimBlanks(std::string_view s) noexcept {
    const std::size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

// The whole of `s` as a number. strtod wants the C locale's decimal point.
[[nodiscard]] inline std::optional<double> wholeNumber(std::string_view s) {
    std::string text(s);
    if (const char* const point = std::localeconv()->decimal_point;
        std::string_view(point) != ".") {
        if (const std::size_t dot = text.find('.'); dot != std::string::npos)
            text.replace(dot, 1, point);
    }
    try {
        std::size_t used = 0;
        const double value = parse_double(text, &used);
        if (used == text.size())
            return value;
    } catch (const std::exception&) {
        // Not a number, or out of range.
    }
    return std::nullopt;
}

// Reads Name(key=value, ...) with each of `keys` exactly once, in any order, with or without
// blanks around keys, values and commas. Stops after the ')'. Returns the values in the order of
// `keys`, or nothing. The caller sets failbit.
//
// v2 wrote no blank after most commas, `alias` for some names and λ for "lambda"; all still read.
template <std::size_t N>
[[nodiscard]] std::optional<std::array<double, N>> readText(
    std::istream& is, std::string_view name, const std::array<std::string_view, N>& keys,
    std::string_view alias = {}) {
    constexpr std::size_t kLongest = 512;  // no valid text comes near this
    const std::istream::sentry skippedBlanks(is);
    if (!skippedBlanks)
        return std::nullopt;

    std::string text;
    for (char c = '\0'; text.size() < kLongest && is.get(c);) {
        text.push_back(c);
        if (c == ')')
            break;
    }
    const std::size_t open = text.find('(');
    if (open == std::string::npos || text.back() != ')')
        return std::nullopt;
    const std::string_view head = std::string_view(text).substr(0, open);
    if (head != name && (alias.empty() || head != alias))
        return std::nullopt;

    std::array<double, N> values{};
    std::array<bool, N> seen{};
    std::string_view rest = std::string_view(text).substr(open + 1, text.size() - open - 2);
    for (std::size_t field = 0; field < N; ++field) {
        const std::size_t comma = rest.find(',');
        if ((comma == std::string_view::npos) != (field + 1 == N))
            return std::nullopt;
        const std::string_view item = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);

        const std::size_t equals = item.find('=');
        if (equals == std::string_view::npos)
            return std::nullopt;
        std::string_view key = trimBlanks(item.substr(0, equals));
        if (key == "\xCE\xBB")  // λ in UTF-8
            key = "lambda";
        const auto at =
            static_cast<std::size_t>(std::find(keys.begin(), keys.end(), key) - keys.begin());
        const std::optional<double> value = wholeNumber(trimBlanks(item.substr(equals + 1)));
        if (at == N || seen[at] || !value)
            return std::nullopt;
        seen[at] = true;
        values[at] = *value;
    }
    return values;
}

// A value that must be an int. The range test comes before the cast, which is undefined outside
// it, and rejects NaN (#125, #167).
[[nodiscard]] inline std::optional<int> exactInt(double value) noexcept {
    if (!(value >= static_cast<double>(std::numeric_limits<int>::min()) &&
          value <= static_cast<double>(std::numeric_limits<int>::max()) &&
          value == std::floor(value)))
        return std::nullopt;
    return static_cast<int>(value);
}

}  // namespace stats::detail
