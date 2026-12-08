# TINIE quantization library (not included)

This folder is intentionally empty in the public repository.

The QAT (quantization-aware training) mode of `Scripts/training/main.py`
depends on Texas Instruments' **TINIE Quantization** library, which is
proprietary TI software and is not redistributed here.

**To run QAT training, contact Texas Instruments to obtain the library.**

Once you have it, place its contents in this folder so the layout is:

```
Scripts/training/tinie_quantization_utd_092025/
├── quantization/
│   ├── __init__.py
│   ├── quantize.py
│   ├── q_modules.py
│   ├── integer_transform.py
│   └── helper_functions.py
└── ...
```

Alternatively, point `main.py` at another location with
`--qat-lib <path-to-library>`.

Float training (`--mode float`) does not need this library.
