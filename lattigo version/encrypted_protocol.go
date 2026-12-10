package main

// Protocol 1, equations (16)--(19). The server holds no secret keys.
// This is a local multi-party numerical experiment, not a network service.
import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

type PolynomialSpec struct {
	Domain       [2]float64 `json:"domain"`
	Coefficients []float64  `json:"coefficients"`
}
type PublicProblem struct {
	SampleBasis       [][]float64    `json:"sample_basis,omitempty"`       // public maneuver basis B
	SampleCoordinates [][]float64    `json:"sample_coordinates,omitempty"` // public Z; Samples = Z B^T
	ID                string         `json:"id"`
	Mu                [][2]float64   `json:"mu"`        // normalized public sample encounter means
	Samples           [][]float64    `json:"samples"`   // public impulses / DVScale
	Cost              []float64      `json:"cost"`      // exp(-energy/tau)/K
	Threshold         float64        `json:"threshold"` // 2 log(R^2/(2 PcMax covarianceScale))
	DVScale           float64        `json:"dv_scale"`
	InvDet            PolynomialSpec `json:"inv_det"`
	LogDet            PolynomialSpec `json:"log_det"`
	Weight            PolynomialSpec `json:"weight"`
	InvDen            PolynomialSpec `json:"inv_den"`
}
type LocalCase struct {
	Public PublicProblem `json:"public"`
	// Local simulation input: each matrix belongs to the corresponding operator.
	// Never supplied to Server.Evaluate.
	PrivateParts [2][2][2]float64 `json:"private_parts"`
}
type ProtocolRequest struct {
	Repetitions int         `json:"repetitions,omitempty"`
	Warmup      bool        `json:"warmup,omitempty"`
	Cases       []LocalCase `json:"cases"`
	ScaleBits   int         `json:"scale_bits"`
	CKKSProfile string      `json:"ckks_profile,omitempty"`
}
type ProtocolResult struct {
	Repeat          int       `json:"repeat"`
	ID              string    `json:"id"`
	DeltaV          []float64 `json:"delta_v"`
	Seconds         float64   `json:"seconds"`
	EncryptSeconds  float64   `json:"encrypt_seconds"`
	FinalizeSeconds float64   `json:"finalize_seconds"`
	OutputLevel     int       `json:"output_level"`
	InputBytes      int       `json:"input_bytes"`
	OutputBytes     int       `json:"output_bytes"`
}
type ProtocolResponse struct {
	Results      []ProtocolResult       `json:"results"`
	SetupSeconds float64                `json:"setup_seconds"`
	Parameters   map[string]interface{} `json:"parameters"`
}
type Server struct {
	params ckks.Parameters
	eval   *ckks.Evaluator
}

// must stops a local simulation on any cryptographic API error.
func must(err error) {
	if err != nil {
		panic(err)
	}
}

// add allocates a ciphertext sum without mutating either input.
func (s *Server) add(a *rlwe.Ciphertext, b interface{}) *rlwe.Ciphertext {
	c, err := s.eval.AddNew(a, b)
	must(err)
	return c
}

// sub allocates a ciphertext difference.
func (s *Server) sub(a, b *rlwe.Ciphertext) *rlwe.Ciphertext {
	c, err := s.eval.SubNew(a, b)
	must(err)
	return c
}

// mul multiplies ciphertexts or plaintext vectors and rescales one level.
func (s *Server) mul(a *rlwe.Ciphertext, b interface{}) *rlwe.Ciphertext {
	c, err := s.eval.MulRelinNew(a, b)
	must(err)
	must(s.eval.Rescale(c, c))
	return c
}

// poly maps the declared interval to [-1,1] and evaluates Chebyshev coefficients.
func (s *Server) poly(a *rlwe.Ciphertext, spec PolynomialSpec) *rlwe.Ciphertext {
	p := polynomial.NewPolynomial(bignum.NewPolynomial(bignum.Chebyshev, spec.Coefficients, spec.Domain))
	scale, offset := p.ChangeOfBasis()
	// Encode the affine factor as a vector even when it is an integer.
	// Scalar integer multiplication does not raise the scale in CKKS;
	// unconditionally rescaling that result would destroy precision.
	factor, _ := scale.Float64()
	factors := make([]float64, s.params.MaxSlots())
	for i := range factors {
		factors[i] = factor
	}
	x, err := s.eval.MulNew(a, factors)
	must(err)
	must(s.eval.Add(x, offset, x))
	must(s.eval.Rescale(x, x))
	y, err := polynomial.NewEvaluator(s.params, s.eval).Evaluate(x, p, s.params.DefaultScale())
	must(err)
	return y
}

// sum reduces one SIMD batch using public rotation keys.
func (s *Server) sum(a *rlwe.Ciphertext) *rlwe.Ciphertext {
	out := a.CopyNew()
	// Sum one full SIMD batch and replicate its total in every slot.
	for step := 1; step < s.params.MaxSlots(); step *= 2 {
		r, err := s.eval.RotateNew(out, step)
		must(err)
		must(s.eval.Add(out, r, out))
	}
	return out
}

// Evaluate receives only public samples/polynomials and encrypted owner matrices.
// No decryption or refresh by decryption is used anywhere in this circuit.
func (s *Server) Evaluate(p PublicProblem, parts [2][4]*rlwe.Ciphertext) [2]*rlwe.Ciphertext {
	var cov [4]*rlwe.Ciphertext
	for j := 0; j < 4; j++ {
		cov[j] = s.add(parts[0][j], parts[1][j])
	}
	det := s.sub(s.mul(cov[0], cov[3]), s.mul(cov[1], cov[2]))
	invDet := s.poly(det, p.InvDet)
	logDet := s.poly(det, p.LogDet)
	var inv [4]*rlwe.Ciphertext
	inv[0] = s.mul(invDet, cov[3])
	inv[3] = s.mul(invDet, cov[0])
	// Put minus signs in public quadratic coefficients to save levels.
	inv[1] = s.mul(invDet, cov[1])
	inv[2] = s.mul(invDet, cov[2])
	// Covariance polynomials are shared by every sample batch.
	threshold := s.add(s.sub(s.sub(det, det), logDet), p.Threshold)
	slots, dim := s.params.MaxSlots(), len(p.Samples[0])
	half := dim / 2
	var denominator *rlwe.Ciphertext
	var numerators [2]*rlwe.Ciphertext
	for start := 0; start < len(p.Cost); start += slots {
		end := min(start+slots, len(p.Cost))
		psi := [4][]float64{}
		for j := range psi {
			psi[j] = make([]float64, slots)
		}
		cost := make([]float64, slots)
		for slot := 0; slot < slots; slot++ {
			k := start + slot
			m := p.Mu[start] // Nonlinear padding stays in-domain; linear padding is zero.
			if k < end {
				m = p.Mu[k]
				cost[slot] = p.Cost[k]
			}
			psi[0][slot], psi[1][slot] = m[0]*m[0], -m[0]*m[1]
			psi[2][slot], psi[3][slot] = -m[0]*m[1], m[1]*m[1]
		}
		q := s.mul(inv[0], psi[0])
		for j := 1; j < 4; j++ {
			q = s.add(q, s.mul(inv[j], psi[j]))
		}
		w := s.poly(s.sub(threshold, q), p.Weight)
		den := s.sum(s.mul(w, cost))
		if denominator == nil {
			denominator = den
		} else {
			denominator = s.add(denominator, den)
		}
		if len(p.SampleBasis) > 0 {
			// Phi w = B (Z w): reduce only the public proposal coordinates.
			// Each scalar is replicated across slots, then B packs owner outputs.
			for coordinate := range p.SampleCoordinates[0] {
				coefficients := make([]float64, slots)
				for k := start; k < end; k++ {
					coefficients[k-start] = p.Cost[k] * p.SampleCoordinates[k][coordinate]
				}
				numerator := s.sum(s.mul(w, coefficients))
				for owner := range numerators {
					basis := make([]float64, slots)
					nonzero := false
					for j := 0; j < half; j++ {
						basis[j] = p.SampleBasis[owner*half+j][coordinate]
						nonzero = nonzero || basis[j] != 0
					}
					if !nonzero {
						continue
					}
					term := s.mul(numerator, basis)
					if numerators[owner] == nil {
						numerators[owner] = term
					} else {
						numerators[owner] = s.add(numerators[owner], term)
					}
				}
			}
		} else {
			// One row-wise dot product per maneuver coordinate; SIMD slots hold samples.
			terms := make([]*rlwe.Ciphertext, dim)
			jobs := make(chan int, dim)
			var workers sync.WaitGroup
			for worker := 0; worker < min(1, runtime.GOMAXPROCS(0)); worker++ {
				workers.Add(1)
				go func() {
					defer workers.Done()
					for coordinate := range jobs {
						coefficients := make([]float64, slots)
						nonzero := false
						for k := start; k < end; k++ {
							v := p.Cost[k] * p.Samples[k][coordinate]
							coefficients[k-start] = v
							nonzero = nonzero || v != 0
						}
						if !nonzero {
							continue
						}
						numerator := s.sum(s.mul(w, coefficients))
						mask := make([]float64, slots)
						mask[coordinate%half] = 1
						terms[coordinate] = s.mul(numerator, mask)
					}
				}()
			}
			for j := 0; j < dim; j++ {
				jobs <- j
			}
			close(jobs)
			workers.Wait()
			for j, term := range terms {
				if term == nil {
					continue
				}
				owner := j / half
				if numerators[owner] == nil {
					numerators[owner] = term
				} else {
					numerators[owner] = s.add(numerators[owner], term)
				}
			}
		}
	}
	// Normalize once after combining all sample batches.
	reciprocal := s.poly(denominator, p.InvDen)
	var outputs [2]*rlwe.Ciphertext
	for owner := range outputs {
		if numerators[owner] == nil {
			numerators[owner] = s.sub(denominator, denominator)
		}
		outputs[owner] = s.mul(numerators[owner], reciprocal)
	}
	return outputs
}

// validateProblem checks public dimensions and polynomial specifications before setup.
func validateProblem(p PublicProblem, slots int) error {
	if len(p.Cost) == 0 || len(p.Mu) != len(p.Cost) || len(p.Samples) != len(p.Cost) {
		return fmt.Errorf("case %s: sample, mean and cost lengths must agree and be nonzero", p.ID)
	}
	d := len(p.Samples[0])
	if d == 0 || d%6 != 0 || d/2 > slots {
		return fmt.Errorf("invalid maneuver dimension")
	}
	if p.DVScale <= 0 || !finite(p.DVScale) || !finite(p.Threshold) {
		return fmt.Errorf("invalid scaling")
	}
	for k := range p.Cost {
		if len(p.Samples[k]) != d || p.Cost[k] < 0 || !finite(p.Cost[k]) {
			return fmt.Errorf("invalid sample/cost")
		}
		for _, v := range p.Samples[k] {
			if !finite(v) {
				return fmt.Errorf("nonfinite sample")
			}
		}
		for _, v := range p.Mu[k] {
			if !finite(v) {
				return fmt.Errorf("nonfinite geometry")
			}
		}
	}
	if len(p.SampleBasis) > 0 || len(p.SampleCoordinates) > 0 {
		if len(p.SampleBasis) != d || len(p.SampleCoordinates) != len(p.Cost) {
			return fmt.Errorf("invalid public factorization dimensions")
		}
		rank := len(p.SampleBasis[0])
		if rank == 0 || rank > d {
			return fmt.Errorf("invalid public factorization rank")
		}
		for _, row := range p.SampleBasis {
			if len(row) != rank {
				return fmt.Errorf("ragged public basis")
			}
			for _, v := range row {
				if !finite(v) {
					return fmt.Errorf("nonfinite public basis")
				}
			}
		}
		for k, z := range p.SampleCoordinates {
			if len(z) != rank {
				return fmt.Errorf("ragged public coordinates")
			}
			for _, v := range z {
				if !finite(v) {
					return fmt.Errorf("nonfinite public coordinates")
				}
			}
			for j := 0; j < d; j++ {
				value := 0.0
				for r := range z {
					value += p.SampleBasis[j][r] * z[r]
				}
				if math.Abs(value-p.Samples[k][j]) > 1e-10*(1+math.Abs(p.Samples[k][j])) {
					return fmt.Errorf("public factorization changes samples")
				}
			}
		}
	}
	for _, spec := range []PolynomialSpec{p.InvDet, p.LogDet, p.Weight, p.InvDen} {
		if !finite(spec.Domain[0]) || !finite(spec.Domain[1]) || spec.Domain[0] >= spec.Domain[1] || len(spec.Coefficients) < 2 || len(spec.Coefficients) > 256 {
			return fmt.Errorf("invalid polynomial")
		}
		for _, v := range spec.Coefficients {
			if !finite(v) {
				return fmt.Errorf("nonfinite polynomial")
			}
		}
	}
	if p.InvDet.Domain[0] <= 0 || p.LogDet.Domain[0] <= 0 || p.InvDen.Domain[0] <= 0 {
		return fmt.Errorf("log/reciprocal domains must be positive")
	}
	return nil
}
func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// runLocalProtocol orchestrates trusted owner roles and the ciphertext-only server locally.
func runLocalProtocol(request ProtocolRequest) ProtocolResponse {
	if request.Repetitions == 0 {
		request.Repetitions = 1
	}
	if request.Repetitions < 1 || request.Repetitions > 1000 {
		panic("invalid repetition count")
	}
	if request.ScaleBits == 0 {
		request.ScaleBits = 50
	}
	if request.CKKSProfile == "" {
		request.CKKSProfile = "128bit"
	}
	params := camParameters(request.ScaleBits, request.CKKSProfile)
	profile, securityBits := "128-bit classical-security target", 128
	if request.CKKSProfile == "verification" {
		profile, securityBits = "low-security numerical verification only", 0
	}
	for _, c := range request.Cases {
		must(validateProblem(c.Public, params.MaxSlots()))
	}
	started := time.Now()
	// Rotations occur only after covariance and weight polynomials.
	rotationLevel := 0
	for _, c := range request.Cases {
		d1 := int(math.Ceil(math.Log2(float64(len(c.Public.InvDet.Coefficients)))))
		d2 := int(math.Ceil(math.Log2(float64(len(c.Public.Weight.Coefficients)))))
		rotationLevel = max(rotationLevel, params.MaxLevel()-d1-d2-6)
	}
	owners, pk, evk := collectiveSetup(params, rotationLevel)
	server := Server{params, ckks.NewEvaluator(params, evk)}
	response := ProtocolResponse{
		SetupSeconds: time.Since(started).Seconds(),
		Parameters: map[string]interface{}{
			"profile": profile, "ckks_profile": request.CKKSProfile, "lattigo": "v6.2.0",
			"log_n": params.LogN(), "slots": params.MaxSlots(), "log_qp": params.LogQP(),
			"log_scale": params.LogDefaultScale(), "max_level": params.MaxLevel(),
			"log_q": append([]int{60}, repeatInt(request.ScaleBits, 30)...), "log_p": []int{60, 60, 60},
			"workers": min(1, runtime.GOMAXPROCS(0)), "security_bits": securityBits, "secret": "uniform ternary", "error_sigma": 3.2, "rotation_key_level": rotationLevel, "bootstrapping": false, "parties": 2, "key_switch_sigma": 1 << 20,
		},
	}
	evaluationCases := make([]LocalCase, 0, request.Repetitions*len(request.Cases)+1)
	offset := 0
	if request.Warmup {
		evaluationCases = append(evaluationCases, request.Cases[0])
		offset = 1
	}
	for repeat := 0; repeat < request.Repetitions; repeat++ {
		evaluationCases = append(evaluationCases, request.Cases...)
	}
	for index, c := range evaluationCases {
		started = time.Now()
		var encrypted [2][4]*rlwe.Ciphertext
		bytesIn := 0
		for i := range owners {
			encrypted[i] = owners[i].encryptCovariance(c.PrivateParts[i], params, pk)
			for _, ct := range encrypted[i] {
				bytesIn += ct.BinarySize()
			}
		}
		encryptSeconds := time.Since(started).Seconds()
		started = time.Now()
		out := server.Evaluate(c.Public, encrypted)
		evalSeconds := time.Since(started).Seconds()
		started = time.Now()
		dv := make([]float64, 0, len(c.Public.Samples[0]))
		half := len(c.Public.Samples[0]) / 2
		bytesOut := 0
		for i := range owners {
			switched := switchToOwner(params, owners, i, out[i])
			values := owners[i].decryptFinal(params, switched)
			for _, v := range values[:half] {
				dv = append(dv, v*c.Public.DVScale)
			}
			bytesOut += switched.BinarySize()
		}
		if request.Warmup && index == 0 {
			continue
		}
		response.Results = append(response.Results, ProtocolResult{
			Repeat: (index - offset) / len(request.Cases), ID: c.Public.ID, DeltaV: dv, Seconds: evalSeconds, EncryptSeconds: encryptSeconds,
			FinalizeSeconds: time.Since(started).Seconds(), OutputLevel: out[0].Level(),
			InputBytes: bytesIn, OutputBytes: bytesOut,
		})
	}
	return response
}
func repeatInt(value, n int) []int {
	v := make([]int, n)
	for i := range v {
		v[i] = value
	}
	return v
}

// camParameters selects the 128-bit target or the low-security verification ring.
// The 128bit profile targets classical lattice security with uniform ternary secrets.
// Lattigo v6.2.0 examples allow logQP=1761 at logN=16; this chain uses at most 1740.
// https://pkg.go.dev/github.com/tuneinsight/lattigo/v6@v6.2.0/examples
// This parameter target is not a security audit of the full application.
func camParameters(scaleBits int, profile string) ckks.Parameters {
	if scaleBits != 35 && scaleBits != 40 && scaleBits != 45 && scaleBits != 50 {
		panic("supported CKKS scales: 35, 40, 45, 50 bits")
	}
	logN := 16
	switch profile {
	case "128bit":
	case "verification":
		logN = 11 // Numerical verification only; this modulus is not secure at N=2048.
	default:
		panic("supported CKKS profiles: 128bit, verification")
	}
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: logN, LogQ: append([]int{60}, repeatInt(scaleBits, 30)...),
		LogP: []int{60, 60, 60}, LogDefaultScale: scaleBits,
	})
	must(err)
	if profile == "128bit" && p.LogQP() > 1761 {
		panic("CKKS modulus exceeds the published 128-bit parameter budget")
	}
	return p
}
