#include <sve/sve.hpp>
#include <iostream>
#include <vector>
#include <numeric>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>

template <typename T>
void test()
{
    using namespace sve::experimental;
    using simd_t = sve::experimental::simd<T>;

    std::vector<T> r1(simd_t::size());
    std::iota(r1.begin(), r1.end(), 0);
    auto r2 = r1, r3 = r1;
    std::inclusive_scan(r1.begin(), r1.end(), r2.begin());
    std::exclusive_scan(r1.begin(), r1.end(), r3.begin(), 0);

    simd_t x1 = simd_t(sve_impl::simd_impl<T>::index0123);
    simd_t x2 = inclusive_scan(x1, [](auto a, auto b){return a + b;});
    simd_t x3 = exclusive_scan(x1, [](auto a, auto b){return a + b;}, T(0));

    std::cout << x1 << '\n';
    std::cout << x2 << '\n';
    std::cout << x3 << "\n\n";

    simd_t x4(r1.data(), sve::experimental::vector_aligned);
    simd_t x5(r2.data(), sve::experimental::vector_aligned);
    simd_t x6(r3.data(), sve::experimental::vector_aligned);

    std::cout << x4 << '\n';
    std::cout << x5 << '\n';
    std::cout << x6 << "\n\n";

    assert((x1 == x4).popcount() == simd_t::size());
    assert((x2 == x5).popcount() == simd_t::size());
    assert((x3 == x6).popcount() == simd_t::size());
}

// inclusive_scan and exclusive_scan with operations other than addition and
// an init other than zero, against the scalar scans of random values
int failures = 0;

template <typename T, typename Op>
void check_op(Op op, T init, char const* name, unsigned seed)
{
    using namespace sve::experimental;
    using simd_t = simd<T>;
    std::size_t const size = simd_t::size();

    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(0, 100);
    std::vector<T> values(size);
    for (auto& v : values)
    {
        v = static_cast<T>(dist(gen));
    }

    std::vector<T> expected_inclusive(size), expected_exclusive(size);
    std::inclusive_scan(
        values.begin(), values.end(), expected_inclusive.begin(), op);
    std::exclusive_scan(
        values.begin(), values.end(), expected_exclusive.begin(), init, op);

    simd_t const x(values.data(), element_aligned);
    std::vector<T> inclusive(size), exclusive(size);
    inclusive_scan(x, op).copy_to(inclusive.data(), element_aligned);
    exclusive_scan(x, op, init).copy_to(exclusive.data(), element_aligned);

    if (inclusive != expected_inclusive)
    {
        ++failures;
        std::cout << "inclusive_scan with " << name
                  << " failed for sizeof(T) = " << sizeof(T) << '\n';
    }
    if (exclusive != expected_exclusive)
    {
        ++failures;
        std::cout << "exclusive_scan with " << name
                  << " failed for sizeof(T) = " << sizeof(T) << '\n';
    }
}

template <typename T>
void test_ops(unsigned seed)
{
    check_op<T>([](auto a, auto b) { return a + b; }, T(7), "plus", seed);
    if constexpr (std::is_unsigned_v<T>)
    {
        // products of signed lanes would overflow
        check_op<T>([](auto a, auto b) { return a * b; }, T(3), "multiplies",
            seed);
    }
    check_op<T>([](auto a, auto b) { return a | b; }, T(64), "bit_or", seed);
    check_op<T>([](auto a, auto b) { return a ^ b; }, T(5), "bit_xor", seed);
    check_op<T>(
        [](auto a, auto b) {
            using std::max;
            return max(a, b);
        },
        T(50), "max", seed);
}

int main()
{
    for (unsigned seed = 0; seed != 20; ++seed)
    {
        test_ops<uint8_t>(seed);
        test_ops<uint16_t>(seed);
        test_ops<uint32_t>(seed);
        test_ops<uint64_t>(seed);
        test_ops<int32_t>(seed);
    }

    test<uint8_t>();
    test<int8_t>();
    test<uint16_t>();
    test<int16_t>();
    test<uint32_t>();
    test<int32_t>();
    test<float16_t>();
    test<float32_t>();
    test<float64_t>();

    if (failures != 0)
    {
        std::cout << failures << " failures\n";
        return 1;
    }
    return 0;
}
