# Camera mount for a LeKiwi robot

Holds an Intel RealSense D455 under the top plate of a [LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi) robot, tilted
5 degrees down. Three M3 screws go through the plate into nuts held in the mount; two M4 screws hold the camera.

```bash
pixi run -e cad python examples/lekiwi_d455_mount/mount.py out/mount       # STEP and print-ready STL
pixi run -e cad python examples/lekiwi_d455_mount/stiffness.py --help      # how far it bends, by simulation
```
