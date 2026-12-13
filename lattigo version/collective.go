package main

import (
	"fmt"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

type Operator struct{ secret *rlwe.SecretKey }

// The combined secret key is never constructed. Each owner contributes protocol
// shares to public-key, two-round relinearization-key, and Galois-key generation.
func collectiveSetup(params ckks.Parameters, rotationLevels ...int) ([2]Operator, *rlwe.PublicKey, *rlwe.MemEvaluationKeySet) {
	var owners [2]Operator
	kgen := rlwe.NewKeyGenerator(params)
	for i := range owners {
		owners[i].secret = kgen.GenSecretKeyNew()
	}
	crs, err := sampling.NewPRNG()
	must(err)
	engines := newOperatorProtocols(params)

	ckg := engines[0].PublicKey
	crp := ckg.SampleCRP(crs)
	var publicShares [2]multiparty.PublicKeyGenShare
	for i := range owners {
		publicShares[i] = engines[i].PublicKey.AllocateShare()
		engines[i].PublicKey.GenShare(owners[i].secret, crp, &publicShares[i])
	}
	combined := ckg.AllocateShare()
	ckg.AggregateShares(publicShares[0], publicShares[1], &combined)
	pk := rlwe.NewPublicKey(params)
	ckg.GenPublicKey(combined, crp, pk)

	rkg := engines[0].Relinearization
	rcrp := rkg.SampleCRP(crs)
	var ephemeral [2]*rlwe.SecretKey
	var round1, round2 [2]multiparty.RelinearizationKeyGenShare
	for i := range owners {
		ephemeral[i], round1[i], round2[i] = engines[i].Relinearization.AllocateShare()
		engines[i].Relinearization.GenShareRoundOne(owners[i].secret, rcrp, ephemeral[i], &round1[i])
	}
	_, agg1, agg2 := rkg.AllocateShare()
	rkg.AggregateShares(round1[0], round1[1], &agg1)
	for i := range owners {
		engines[i].Relinearization.GenShareRoundTwo(ephemeral[i], owners[i].secret, agg1, &round2[i])
	}
	rkg.AggregateShares(round2[0], round2[1], &agg2)
	rlk := rlwe.NewRelinearizationKey(params)
	rkg.GenRelinearizationKey(agg1, agg2, rlk)

	level := params.MaxLevel()
	if len(rotationLevels) > 0 {
		level = rotationLevels[0]
	}
	keyParams := rlwe.EvaluationKeyParameters{LevelQ: &level}
	gkg := engines[0].Galois
	keys := make([]*rlwe.GaloisKey, 0)
	for step := 1; step < params.MaxSlots(); step *= 2 {
		gal := params.GaloisElement(step)
		gcrp := gkg.SampleCRP(crs, keyParams)
		shares := [2]multiparty.GaloisKeyGenShare{engines[0].Galois.AllocateShare(keyParams), engines[1].Galois.AllocateShare(keyParams)}
		for i := range owners {
			must(engines[i].Galois.GenShare(owners[i].secret, gal, gcrp, &shares[i]))
		}
		agg := gkg.AllocateShare(keyParams)
		must(gkg.AggregateShares(shares[0], shares[1], &agg))
		key := rlwe.NewGaloisKey(params, keyParams)
		must(gkg.GenGaloisKey(agg, gcrp, key))
		keys = append(keys, key)
	}
	return owners, pk, rlwe.NewMemEvaluationKeySet(rlk, keys...)
}

// encryptCovariance validates and encrypts one owner's normalized private matrix.
func (o Operator) encryptCovariance(cov [2][2]float64, params ckks.Parameters, pk *rlwe.PublicKey) [4]*rlwe.Ciphertext {
	if !finite(cov[0][0]) || !finite(cov[1][1]) || !finite(cov[0][1]) || !finite(cov[1][0]) ||
		cov[0][1] != cov[1][0] || cov[0][0] <= 0 || cov[0][0]*cov[1][1]-cov[0][1]*cov[1][0] <= 0 {
		panic(fmt.Errorf("operator covariance must be finite symmetric positive definite"))
	}
	enc := rlwe.NewEncryptor(params, pk)
	ecd := ckks.NewEncoder(params)
	var out [4]*rlwe.Ciphertext
	for j := 0; j < 4; j++ {
		values := make([]float64, params.MaxSlots())
		for k := range values {
			values[k] = cov[j/2][j%2]
		}
		pt := ckks.NewPlaintext(params, params.MaxLevel())
		must(ecd.Encode(values, pt))
		var err error
		out[j], err = enc.EncryptNew(pt)
		must(err)
	}
	return out
}

// switchToOwner combines both switching shares without reconstructing a secret key.
func switchToOwner(params ckks.Parameters, owners [2]Operator, recipient int, ct *rlwe.Ciphertext) *rlwe.Ciphertext {
	zero := rlwe.NewSecretKey(params)
	var shares [2]multiparty.KeySwitchShare
	var protocols [2]multiparty.KeySwitchProtocol
	for i := range owners {
		var err error
		protocols[i], err = multiparty.NewKeySwitchProtocol(params, ring.DiscreteGaussian{Sigma: 1 << 20, Bound: 6 * (1 << 20)})
		must(err)
		shares[i] = protocols[i].AllocateShare(ct.Level())
		target := zero
		if i == recipient {
			target = owners[i].secret
		}
		protocols[i].GenShare(owners[i].secret, target, ct, &shares[i])
	}
	combined := protocols[0].AllocateShare(ct.Level())
	must(protocols[0].AggregateShares(shares[0], shares[1], &combined))
	out := ckks.NewCiphertext(params, 1, ct.Level())
	protocols[0].KeySwitch(ct, combined, out)
	return out
}

// decryptFinal is owner-local and is called only for the final maneuver.
func (o Operator) decryptFinal(params ckks.Parameters, ct *rlwe.Ciphertext) []float64 {
	pt := rlwe.NewDecryptor(params, o.secret).DecryptNew(ct)
	values := make([]float64, params.MaxSlots())
	must(ckks.NewEncoder(params).Decode(pt, values))
	return values
}
