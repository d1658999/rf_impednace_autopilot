# RF Impedance Autopilot

Desktop PyQt6 tool for loading Touchstone data, previewing matching networks (L/Pi/T), and running auto-tune optimization.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch:
   ```bash
   python main.py
   ```

## Usage

1. Open a Touchstone file (`.s1p`, `.s2p`, `.s3p`, `.s4p`, `.snp`) from **File → Open** or **Ctrl+O**.
2. Select port/topology and set target frequency + Z0.
3. Adjust manual C/L controls for live preview, click **Auto-Tune** for the selected port, or **Auto-Tune All Ports** to tune every available port (up to 4).
4. Export current setup/result text via **File → Export Results** or **Ctrl+S**.

## Notes

- Invalid tuning states (for example target frequency outside loaded range) show an error dialog.
- Malformed/unsupported Touchstone files show an error dialog on open.
