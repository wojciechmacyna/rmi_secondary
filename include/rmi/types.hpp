#pragma once
#include <cstddef>
#include <limits>

using key_type = int;
using position_type = std::size_t;
inline constexpr position_type position_tombstone =
	std::numeric_limits<position_type>::max();