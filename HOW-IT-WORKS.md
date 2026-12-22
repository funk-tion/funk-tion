# How it works

The ship, sea and sky are simulated and ray traced in Python with NumPy, then drawn with printable ASCII characters on one flat background color. Pillow measures the font and writes the GIF. The code is in [abyss.py](abyss.py).

## 1. The ocean

The sea is a sum of thousands of waves. Their energies follow the JONSWAP spectrum, which was fitted to measurements of real wind-driven seas. An inverse FFT adds them all up at once, a method from Jerry Tessendorf's work on ocean rendering:

$$h(\mathbf{x},t)=\sum_{\mathbf{k}}\left(h_0(\mathbf{k})e^{i\omega t}+h_0^*(-\mathbf{k})e^{-i\omega t}\right)e^{i\mathbf{k}\cdot\mathbf{x}}$$

Each wave moves at its deep-water speed, set by $\omega^2=g\lvert\mathbf{k}\rvert$. Rounding every $\omega$ to a whole number of cycles per 4.8 second loop is what makes the GIF repeat without a jump.

Water also shifts sideways toward the crests, which sharpens them. Where the Jacobian of that shift gets small, the surface is close to folding over itself, and foam appears.

## 2. The ship

The ship is built from convex solids, each one a set of planes, and rays are tested against them exactly. To make it float, a plane is fitted by least squares to the water under the hull. That plane gives the heave, pitch and roll shown in the bottom corner. Pitch is exaggerated and roll is damped, for looks.

## 3. The light

- **Reflections:** Schlick's approximation sets how much the water reflects, $F=F_0+(1-F_0)(1-\cos\theta)^5$. Reflected rays are traced back to the ship and sky.
- **Sun and moon glitter:** wave slopes are treated as a bell curve, as in Cox and Munk's work, to estimate how much of each patch is tilted just right to flash.
- **Wake:** its arms open at Kelvin's angle, 19.47° on each side.
- **Clouds:** layers of noise, bent by more noise.

## 4. The characters

The picture is a grid of 200 × 78 characters. Each cell is sampled as a 4 × 8 patch of light, and every candidate character is measured the same way, so the closest shape wins. Smooth areas have no shape to match, so they use brightness ramps, with a different one for sky, sea and ship.

A character is kept from one frame to the next when its replacement would look nearly the same. That calms the flicker and shrinks the file.

## Run it

```bash
pip install numpy pillow
python abyss.py --still   # one frame, abyss.png
python abyss.py           # the full loop, abyss.gif
```

It uses the Menlo font that comes with macOS. On other systems, point `MENLO` in the script at a bold monospace font.
