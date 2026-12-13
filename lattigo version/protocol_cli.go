package main

import (
	"encoding/json"
	"fmt"
	"os"
)

// protocolCLI reads local simulation inputs and returns JSON results or an explicit error.
func protocolCLI() {
	defer func() {
		if err := recover(); err != nil {
			fmt.Fprintln(os.Stderr, "encrypted CAM:", err)
			os.Exit(1)
		}
	}()
	var request ProtocolRequest
	decoder := json.NewDecoder(os.Stdin)
	decoder.DisallowUnknownFields()
	must(decoder.Decode(&request))
	if len(request.Cases) == 0 {
		panic("no cases supplied")
	}
	response := runLocalProtocol(request)
	must(json.NewEncoder(os.Stdout).Encode(response))
}
