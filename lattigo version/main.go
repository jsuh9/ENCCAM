package main

import (
	"fmt"
	"math"
	"os"
)

func main() {
	if len(os.Args) > 1 && os.Args[1] == "protocol" {
		protocolCLI()
		return
	}
	// Initialization example: uses a published preset, separate from the insecure CAM profile.
	params := ckks128Parameters()

	// 2. Initialize two independent operator protocol instances (no keys yet).
	operators := newOperatorProtocols(params)
	fmt.Printf("CKKS operators=%d N=%d slots=%d log2(QP)=%.1f scale=2^%d levels=%d\n",
		len(operators), params.N(), params.MaxSlots(),
		params.LogQP(), params.LogDefaultScale(), params.MaxLevel())

	// 3. Evaluate Eq. (3) at an example nominal state, in SI units.
	model := TwoBodyModel{Mu: EarthMu}
	// Circular orbit at 7000 km radius; replace with propagated CDM states.
	nominal := State{7e6, 0, 0, 0, math.Sqrt(EarthMu / 7e6), 0}
	ltv := model.Linearize(nominal)
	fmt.Printf("LTV example (7000 km): gravity Jacobian diagonal = [%+.6e %+.6e %+.6e] s^-2\n",
		ltv.A[3][0], ltv.A[4][1], ltv.A[5][2])
}
