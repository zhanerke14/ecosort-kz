# EcoSort KZ
Тұрмыстық қалдықтарды сурет бойынша жіктеу жүйесі / Computer Vision 1.

MobileNetV2, exported to ONNX from the final trained PyTorch checkpoint, classifies glass, metal, paper (including cardboard), and plastic with a fixed 0.75 confidence threshold. Browser-side inference uses ONNX Runtime Web 1.20.1 (WASM); user-selected images remain on the device. No server-side Python, API keys, or additional backend are required.

## Publish on GitHub Pages
Upload these extracted files to the root of a repository named `ecosort-kz`. In Settings → Pages, select Deploy from a branch → main → /(root) → Save. Open the published HTTPS URL. In Safari on iPhone, choose Share → Add to Home Screen.
## Local testing
Run `py -m http.server 8502` in this directory, then open `http://localhost:8502`.

## Attribution
Demo samples: Gary Thung and Mindy Yang, TrashNet, https://github.com/garythung/trashnet . Samples are selected demonstrations, not a standalone accuracy test. ONNX Runtime Web: Microsoft, MIT, see ONNX-Runtime-LICENSE.txt. The final classifier is the same trained checkpoint used in the project. The mobile variant is a PWA, not a native App Store app.
