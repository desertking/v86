#include "softfloat.c"

static const float128_t pi = {{UINT64_C(0x8469898cc51701b8), UINT64_C(0x4000921fb54442d1)}};
static const float128_t half_pi = {{UINT64_C(0x8469898cc51701b8), UINT64_C(0x3fff921fb54442d1)}};
static const float128_t quarter_pi = {{UINT64_C(0x8469898cc51701b8), UINT64_C(0x3ffe921fb54442d1)}};
static const float128_t half = {{0, UINT64_C(0x3ffe000000000000)}};
static const float128_t one = {{0, UINT64_C(0x3fff000000000000)}};

static float128_t atan_unit(float128_t ratio)
{
    const bool reduce = f128M_lt(&half, &ratio);
    if (reduce) {
        float128_t numerator, denominator;
        f128M_sub(&ratio, &one, &numerator);
        f128M_add(&ratio, &one, &denominator);
        f128M_div(&numerator, &denominator, &ratio);
    }

    // The reduced argument has magnitude at most 1/2. The omitted terms
    // are below binary128 rounding at that endpoint.
    float128_t square;
    f128M_mul(&ratio, &ratio, &square);
    float128_t sum = ratio, power = ratio;
    for (uint32_t n = 1; n <= 60; n++) {
        float128_t divisor, term;
        f128M_mul(&power, &square, &power);
        if (!(power.v[0] | (power.v[1] & UINT64_C(0x7fffffffffffffff)))) break;
        ui32_to_f128M(2 * n + 1, &divisor);
        f128M_div(&power, &divisor, &term);
        if (n & 1) f128M_sub(&sum, &term, &sum);
        else f128M_add(&sum, &term, &sum);
    }
    if (reduce) f128M_add(&quarter_pi, &sum, &sum);
    return sum;
}

void x87_fpatan(const extFloat80_t *y, const extFloat80_t *x, extFloat80_t *result)
{
    const bool negative_x = x->signExp >> 15;
    const bool negative_y = y->signExp >> 15;
    const uint_fast8_t rc = softfloat_roundingMode;
    const uint_fast8_t flags = softfloat_exceptionFlags;
    softfloat_roundingMode = softfloat_round_near_even;
    float128_t a, b, angle = {{0, 0}};
    extF80M_to_f128M(y, &a);
    extF80M_to_f128M(x, &b);
    a.v[1] &= UINT64_C(0x7fffffffffffffff);
    b.v[1] &= UINT64_C(0x7fffffffffffffff);
    const uint64_t infinity = UINT64_C(0x7fff000000000000);
    const bool a_inf = a.v[1] == infinity && !a.v[0];
    const bool b_inf = b.v[1] == infinity && !b.v[0];
    if (a.v[1] >= infinity && !a_inf) {
        *result = *y;
        result->signif |= UINT64_C(0x4000000000000000);
        softfloat_roundingMode = rc;
        return;
    }
    if (b.v[1] >= infinity && !b_inf) {
        *result = *x;
        result->signif |= UINT64_C(0x4000000000000000);
        softfloat_roundingMode = rc;
        return;
    }
    if (a_inf && b_inf) {
        angle = quarter_pi;
    } else if (!(a.v[0] | a.v[1]) || b_inf) {
        // atan2(±0, ±0) and atan2(finite, ±Inf) use the x sign.
    } else if (a_inf || !(b.v[0] | b.v[1])) {
        angle = half_pi;
    } else if (f128M_lt(&b, &a)) {
        f128M_div(&b, &a, &angle);
        angle = atan_unit(angle);
        f128M_sub(&half_pi, &angle, &angle);
    } else {
        f128M_div(&a, &b, &angle);
        angle = atan_unit(angle);
    }
    if (negative_x) f128M_sub(&pi, &angle, &angle);
    if (negative_y) angle.v[1] |= UINT64_C(0x8000000000000000);
    softfloat_roundingMode = rc;
    softfloat_exceptionFlags = flags;
    f128M_to_extF80M(&angle, result);
}
