package main

import (
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

const operatorCount = 2

// OperatorProtocols holds one operator's key-generation engines, without keys.
type OperatorProtocols struct {
	PublicKey       multiparty.PublicKeyGenProtocol          // Collective encryption key.
	Relinearization multiparty.RelinearizationKeyGenProtocol // Ciphertext multiplication.
	Galois          multiparty.GaloisKeyGenProtocol          // Slot rotations and sums.
}

// newOperatorProtocols initializes separate engines for the two operators.
// Collective key generation and joint decryption are subsequent steps.
func newOperatorProtocols(params ckks.Parameters) [operatorCount]OperatorProtocols {
	var operators [operatorCount]OperatorProtocols
	for i := range operators {
		operators[i] = OperatorProtocols{
			PublicKey:       multiparty.NewPublicKeyGenProtocol(params),
			Relinearization: multiparty.NewRelinearizationKeyGenProtocol(params),
			Galois:          multiparty.NewGaloisKeyGenProtocol(params),
		}
	}
	return operators
}
