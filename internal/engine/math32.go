package engine

import "math"

// The elementwise kernels work in float32: the model itself is float32, so
// round-tripping every element through float64 (as the generic path does)
// costs more than it buys in accuracy.
//
// Erf, Sin, Cos and Exp are the only transcendentals on the hot path, and
// math.Erf/math.Sin in float64 are far more precise than a float32 tensor
// needs. The approximations below are accurate to well under one float32
// ulp of the result, several times faster than their float64 counterparts.

const (
	piOver2   = 1.5707963267948966
	twoOverPi = 0.6366197723675814
)

// erf32 approximates erf(x) to < 1e-7. The polynomial is a degree-15 least
// squares fit of erf(x)/x in x^2 over [0,16], evaluated in float64: the power
// basis of x^2 is too ill-conditioned for float32, and this model's DSP head
// amplifies activation errors enough that a float32 erf (error ~4e-7) pushes
// the waveform past its reference tolerance. |erf(x)| = 1 to within 1.6e-8
// beyond |x| = 4.
var erfCoef = [16]float64{
	1.1283791442e+00, -3.7612563280e-01, 1.1283374390e-01,
	-2.6857009711e-02, 5.2133290528e-03, -8.4726806176e-04,
	1.1697608340e-04, -1.3734438658e-05, 1.3555388044e-06,
	-1.1007504586e-07, 7.1490938320e-09, -3.5870360308e-10,
	1.3293844025e-11, -3.4061622334e-13, 5.3648020834e-15,
	-3.9017933846e-17,
}

func erf32(x float32) float32 {
	if x >= 4 {
		return 1
	}
	if x <= -4 {
		return -1
	}
	u := float64(x) * float64(x)
	u2 := u * u
	u4 := u2 * u2
	u8 := u4 * u4
	// Estrin: four independent short chains instead of one of 15.
	b0 := erfCoef[0] + u*erfCoef[1]
	b1 := erfCoef[2] + u*erfCoef[3]
	b2 := erfCoef[4] + u*erfCoef[5]
	b3 := erfCoef[6] + u*erfCoef[7]
	b4 := erfCoef[8] + u*erfCoef[9]
	b5 := erfCoef[10] + u*erfCoef[11]
	b6 := erfCoef[12] + u*erfCoef[13]
	b7 := erfCoef[14] + u*erfCoef[15]
	p := (b0 + u2*b1) + u4*(b2+u2*b3) + u8*((b4+u2*b5)+u4*(b6+u2*b7))
	return float32(float64(x) * p)
}

const (
	s1 = -1.6666654611e-1
	s2 = 8.3321608736e-3
	s3 = -1.9515295891e-4

	c2 = 4.166664568298827e-2
	c3 = -1.388731625493765e-3
	c4 = 2.443315711809948e-5

	e0 = 1.0000000062e+00
	e1 = 6.9314683771e-01
	e2 = 2.4023109673e-01
	e3 = 5.5478912584e-02
	e4 = 9.6861860905e-03
	e5 = 1.2382417139e-03
	e6 = 2.1871257364e-04
)

// sinCos32 reduces |x| modulo pi/2 in float64 (x is a float32, so the product
// q*pi/2 is exact to well under a float32 ulp) and evaluates Cephes' minimax
// polynomials on the [-pi/4, pi/4] remainder; the quadrant is applied with
// sign-bit arithmetic so there is no data-dependent branch. |error| < 1e-7.
func sinCos32(x float32) (sin, cos float32) {
	ax := math.Float32frombits(math.Float32bits(x) &^ (1 << 31))
	q := int64(float64(ax)*twoOverPi + 0.5)
	r := float32(float64(ax) - float64(q)*piOver2)
	z := r * r
	z2 := z * z
	// Estrin: two short chains each, then combine.
	//   sin(r) = r + r*z*(s1 + z*s2 + z^2*s3)
	//   cos(r) = 1 - z/2 + z^2*(c2 + z*c3 + z^2*c4)
	ps := (s1 + z*s2) + z2*s3
	pc := (c2 + z*c3) + z2*c4
	s := r + (r*z)*ps
	c := (1 - 0.5*z) + z2*pc
	selS, selC := s, c
	if q&1 != 0 {
		selS, selC = c, s
	}
	signSin := uint32(q&2) << 30
	signCos := uint32((q+1)&2) << 30
	sin = math.Float32frombits(math.Float32bits(selS) ^ signSin ^ (math.Float32bits(x) & (1 << 31)))
	cos = math.Float32frombits(math.Float32bits(selC) ^ signCos)
	return sin, cos
}

func sin32(x float32) float32 { s, _ := sinCos32(x); return s }
func cos32(x float32) float32 { _, c := sinCos32(x); return c }

// exp32 approximates e^x to a relative error of ~1e-7, using the usual
// integer/fraction split into a float32 polynomial for 2^f (f in [0,1)).
func exp32(x float32) float32 {
	if x != x {
		return x
	}
	const (
		log2e  = 1.4426950408889634
		cutoff = 88.0
		minExp = -87.0
	)
	if x > cutoff {
		return float32(math.Inf(1))
	}
	if x < minExp {
		return 0
	}
	y := float64(x) * log2e
	k := math.Floor(y)
	f := float32(y - k)
	p := e0 + f*(e1+f*(e2+f*(e3+f*(e4+f*(e5+f*e6)))))
	return p * math.Float32frombits(uint32(int(k)+127)<<23)
}

func sqrt32(x float32) float32 { return float32(math.Sqrt(float64(x))) }

func tanh32(x float32) float32 {
	if x != x {
		return x
	}
	return 1 - 2/(exp32(2*x)+1)
}

func sigmoid32(x float32) float32 { return 1 / (1 + exp32(-x)) }
