# fab-agent

From design intent to a printed part. Describe the part you need in plain words, with key
dimensions and optionally photos of what it has to fit, and fab-agent:

1. turns the description into a checkable set of requirements, asking only what is missing
   (including how the part should join: heat-set inserts, fasteners, print-in-place, snap fits);
2. writes a parametric CAD model in Python (build123d) with fit clearances for the mating parts;
3. checks it is designed for FDM printing (overhangs, wall thickness, bed contact, hole forms);
4. slices it for the Bambu Lab A1 in the material, strength and fineness you choose (PLA, PETG, TPU);
5. checks the G-code against the printer's limits;
6. sends the job to the printer over the local network after you approve it from your phone;
7. follows the print and helps you check the fit, feeding measurements back into calibration.

## License

Apache-2.0. See [LICENSE](LICENSE).
