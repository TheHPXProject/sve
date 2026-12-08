//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// compress(v, mask): the selected lanes moved to the beginning in their
// order, the lanes after them zero, for all lane sizes, against a loop over
// the lanes, with random values and random masks (and all lanes selected,
// none selected, only the first, only the last).

#include <sve/sve.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

int failures = 0;

template <typename T>
void check(std::vector<T> const& values, std::vector<T> const& flags)
{
    using namespace sve::experimental;
    using simd_t = simd<T>;
    std::size_t const size = simd_t::size();

    simd_t const v(values.data(), element_aligned);
    simd_t const f(flags.data(), element_aligned);
    auto const mask = f == simd_t(T(1));

    std::vector<T> result(size);
    compress(v, mask).copy_to(result.data(), element_aligned);

    std::vector<T> expected(size, T(0));
    std::size_t count = 0;
    for (std::size_t i = 0; i != size; ++i)
    {
        if (flags[i] == T(1))
        {
            expected[count++] = values[i];
        }
    }

    if (std::memcmp(result.data(), expected.data(), size * sizeof(T)) != 0)
    {
        ++failures;
        std::cout << "compress failed for sizeof(T) = " << sizeof(T)
                  << ", " << count << " of " << size << " lanes\n";
    }
}

template <typename T>
void test(unsigned seed)
{
    using simd_t = sve::experimental::simd<T>;
    std::size_t const size = simd_t::size();

    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> value(1, 100);
    std::uniform_int_distribution<int> bit(0, 1);

    std::vector<T> values(size);
    std::vector<T> flags(size);
    for (int round = 0; round != 1000; ++round)
    {
        for (std::size_t i = 0; i != size; ++i)
        {
            values[i] = static_cast<T>(value(gen));
            flags[i] = static_cast<T>(bit(gen));
        }
        check(values, flags);
    }

    for (std::size_t i = 0; i != size; ++i)
    {
        values[i] = static_cast<T>(i + 1);
    }
    check(values, std::vector<T>(size, T(1)));
    check(values, std::vector<T>(size, T(0)));

    std::vector<T> first(size, T(0));
    first.front() = T(1);
    check(values, first);

    std::vector<T> last(size, T(0));
    last.back() = T(1);
    check(values, last);
}

int main()
{
    test<std::int8_t>(1);
    test<std::uint8_t>(2);
    test<std::int16_t>(3);
    test<std::uint16_t>(4);
    test<std::int32_t>(5);
    test<std::uint32_t>(6);
    test<std::int64_t>(7);
    test<std::uint64_t>(8);
    test<float>(9);
    test<double>(10);

    std::cout << (failures == 0 ? "compress: all passed\n" : "compress: FAILED\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
