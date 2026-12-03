# References and how far each was checked

All values in `property_data.csv` and in the code come from these sources. Nothing was measured for this project. The data are for regolith **simulants** made on Earth.

**How each value was checked** (the `status` column in the CSV):

- **FT**: read in the full text of the paper or thesis.
- **FT-m**: full text was fetched, but the values were pulled out by an automated summary. **Spot-check against the paper before quoting.**
- **ABS**: read in the abstract only.
- **SEC**: read in a second paper or review that quotes the original. **Check the original before quoting.**

Before relying on any FT-m or SEC value, check it against the original source.

## Material properties

| Key | Reference | Used for |
|---|---|---|
| Indyk2015 | Indyk S.J. (2015). *Structural members produced from unrefined lunar regolith, a structural assessment.* MS thesis, Rutgers University. https://rucore.libraries.rutgers.edu/rutgers-lib/48515/ . Journal version: Indyk S.J., Benaroya H. (2017), Acta Astronautica 140, 517-536, doi:10.1016/j.actaastro.2017.09.018 (its abstract gives 218.8 and 84.6 MPa; the thesis tables give 202.3 and 84.3 MPa; thesis values used). | Compressive strength, crosshead modulus, computed Poisson's ratio, textbook basalt modulus |
| Gualtieri2015 | Gualtieri T., Bandyopadhyay A. (2015). Compressive deformation of porous lunar regolith. Materials Letters 143, 276-278. doi:10.1016/j.matlet.2014.11.153. Values taken from Indyk2015 Table 4-15 (SEC). | Compressive strength, modulus |
| Liu2024 | Liu Y., Zhang X., Chen X., Wang C., Yu Y., Jia Y., Yao W. (2024). Boosting the mechanical and thermal properties of CUG-1A lunar regolith simulant by spark plasma sintering. Crystals 14(12), 1022. doi:10.3390/cryst14121022. | Compressive and flexural strength against porosity, thermal expansion, glass transition, high-temperature conductivity |
| Gines2023a | Gines-Palomares J.-C., Fateri M., Kalhofer E., Schubert T., Meyer L., Kolsch N., Brandic Lipinska M., Davenport R., Imhof B., Waclavicek R., Sperl M., Makaya A., Gunster J. (2023). Laser melting manufacturing of large elements of lunar regolith simulant for paving on the Moon. Scientific Reports 13, 15593. doi:10.1038/s41598-023-42008-1. | Laser-melted strength and density; tile size (about 250 mm); melt depth (about 20 to 25 mm) |
| Gines2023b | Gines-Palomares J.-C., Fateri M., Schubert T., de Peindray d'Ambelle L., Simon S., Gluth G.J.G., Gunster J., Zocca A. (2023). Material aspects of sintering of EAC-1A lunar regolith simulant. Scientific Reports 13, 23053. doi:10.1038/s41598-023-50391-y. | Sintering and softening temperatures |
| Gupta2024 | Gupta N., Dawara V., Kumar A., Viswanathan K. (2024). Synthetic space bricks from lunar and Martian regolith via sintering. Advances in Space Research 74(8), 3902-3915. doi:10.1016/j.asr.2024.06.045; arXiv:2308.14331 (data from the preprint). | One compressive point |
| Caprio2020 | Caprio L., Demir A.G., Previtali B., Colosimo B.M. (2020). Determining the feasible conditions for processing lunar regolith simulant via laser powder bed fusion. Additive Manufacturing 32, 101029. doi:10.1016/j.addma.2019.101029. Value via Azami2024 (SEC). | One compressive point |
| Wang2023 | Wang R., Qiao G., Song G. (2023). Additive manufacturing by laser powder bed fusion and thermal post-treatment of the lunar-regolith-based glass-ceramics for in-situ resource utilization. Construction and Building Materials 392, 132051. Value via Azami2024 (SEC); **citation not independently checked**. | One compressive point |
| Goulas2019 | Goulas A., Binner J.G.P., Engstrom D.S., Harris R.A., Friel R.J. (2019). Mechanical behaviour of additively manufactured lunar regolith simulant components. Proc. IMechE Part L 233(8), 1629-1644. doi:10.1177/1464420718777932. | High-porosity laser powder bed fusion range (plotted, not fitted) |
| Carter2023 | Carter et al. (2023), Space Resources Roundtable; solar powder bed fusion of CSM-LHT-1. Values via Azami2024 (SEC). **Full citation not found.** | Plotted only |
| Azami2024 | Azami M., Kazemi Z., Moazen S., Dube M., Potvin M.-J., Skonieczny K. (2024). A comprehensive review of lunar-based manufacturing and construction. arXiv:2408.05823. | Source of the SEC values above |
| Fateri2019 | Fateri M., Sottong R., Kolbe M., Gamer J., Sperl M., Cowley A. (2019). Thermal properties of processed lunar regolith simulant. Int. J. Applied Ceramic Technology 16(6), 2419-2428. doi:10.1111/ijac.13267. | True density, bulk densities, thermal conductivity, specific heat |
| Kim2021 | Kim Y.-J., Ryu B.H., Jin H., Lee J., Shin H.-S. (2021). Microstructural, mechanical, and thermal properties of microwave-sintered KLS-1 lunar regolith simulant. Ceramics International 47(19), 26891-26897. doi:10.1016/j.ceramint.2021.06.098 (ABS). | Low end of thermal expansion range |
| Gaier | Gaier J.R., Street K.W., Gustafson R.J. Measurement of the solar absorptance and thermal emittance of lunar simulants. NASA NTRS 20100025839 (year about 2010, not confirmed). | Emissivity proxy (powders) |

## Loads, plume and ground

Textbook checks: Timoshenko and Woinowsky-Krieger, *Theory of Plates and Shells* (1959); Carslaw and Jaeger, *Conduction of Heat in Solids* (1959).

| Key | Reference | Used for |
|---|---|---|
| Rogers1972 | Rogers W.F. (1972). Apollo Experience Report: Lunar Module Landing Gear Subsystem. NASA TN D-6850. https://ntrs.nasa.gov/citations/19720018253 | Footpad diameter (37 in), design touchdown speeds, touchdown weight, strut crush loads |
| Ali2026 | Ali R.M., Slagle A.C., Mordasiewicz A., Orphee J., McDonough P.J. (2026). Apollo 11 Lunar Module touchdown dynamics reconstruction. AAS-26-167, NTRS 20260001760. | Touchdown masses |
| Sourcebook | Carrier W.D., Olhoeft G.R., Mendell W. (1991). Physical properties of the lunar surface. Chapter 9 in Heiken, Vaniman, French (eds), *Lunar Sourcebook*, Cambridge University Press. https://www.lpi.usra.edu/publications/books/lunar_sourcebook/pdf/Chapter09.pdf | Regolith density, friction, cohesion, modulus of subgrade reaction, bearing capacity, gravity |
| Hayne2017 | Hayne P.O. et al. (2017). Global regolith thermophysical properties of the Moon from the Diviner Lunar Radiometer Experiment. JGR Planets 122(12), 2371-2400. arXiv:1711.00977. | Regolith conductivity, density, specific heat polynomial, emissivity, surface temperatures |
| Mount2026 | Mount E., Hollister M., McNichol C., Dyke S.J., Ramirez J.A., Sharma A., Bobet A. Lunar landing and launching pad design considerations using ISRU materials. Purdue University. Manuscript dated 6 Dec 2025 on NASA NTRS (20250011152), read in full (FT); journal version Acta Astronautica, doi:10.1016/j.actaastro.2025.11.071 (cited as 2026; **check the year and volume**). | **Plume heat flux (12,555 / 19,879 / 21,523 kW/m2), plume pressure (25 to 42.9 kPa), surface temperature 3,400 C, gas temperature by radius**; 50 t lander load case, impact factor 1.3, 1 m footpad; compacted-regolith subgrade modulus (1,667 / 2,167 / 2,800 kPa/m); allowable stress = 2/3 of tensile strength; their own result (a 14 in, 0.36 m, unjointed pad) |
| Mishra2021 | Mishra S.K., Prasad K.D., Nath P., Agarwal D., Kumar S.S., Bhardwaj A. (2021). Effect of lunar landing on its surface, surrounding environment and hardware: a numerical perspective. Planetary and Space Science 211, 105398. Cited through Mount2026 (SEC); original not read. | Origin of the gas temperatures by radius |
| Jehn2025 | Jehn I.E., Dreyer C.B. (2025). A design methodology for flat slab lunar landing and launch pad systems. Acta Astronautica 231, 175-192. doi:10.1016/j.actaastro.2025.02.046. Cited through Mount2026 (SEC); original not read. | Origin of the plume pressures in Mount2026 Table 2 |
| Mueller2021 | Mueller R.P., Gelino N.J., Sibille L., Dixon K.L., Vu B.T., Kuhns M. (2021). Large vehicle lunar landing surface interaction and in-situ resource based risk mitigation: landing and launch pads. AIAA ASCEND 2021. NTRS 20210022503. | Plume gas temperature near the surface |
| Gelino2022 | Gelino N.J., Mueller R.P., Sibille L., Dixon K.L., Gleeson J., Buckles B. (2022). In-situ lunar launch and landing pad construction with regolith-thermoset polymer composite materials. ASCE Earth and Space 2022. NTRS 20220000334. | Pad size and thickness context |
| Metzger2022 | Metzger P.T., Autry G.W. (2022). The cost of lunar landing pads with a trade study of construction methods. arXiv:2205.00378. | Paver thickness and size used by others (7.62 cm inner, 2.54 cm outer, 45.72 cm square) |
| Marichalar2010 | Marichalar J., Prisbell A., Lumpkin F., LeBeau G. (2010). Study of plume impingement effects in the lunar lander environment. NTRS 20100005366. | Descent engine thrust near touchdown; heating proxy |
| NASA2024 | NASA (2024). Lunar Mobility Drivers and Needs. Moon to Mars Architecture white paper. | Rover cargo: LTV 800 kg uncrewed, Apollo LRV 490 kg |
| Firefly | Firefly Aerospace, Blue Ghost lander page, fireflyspace.com/blue-ghost (read 30 Nov 2026). | Lander payload: up to 240 kg |
| Dyskin2001 | Dyskin A.V., Estrin Y., Kanel-Belov A.J., Pasternak E. (2001). A new concept in design of materials and structures: assemblies of interlocked tetrahedron-shaped elements. Scripta Materialia 44, 2689-2694. **Cited from memory; check before quoting.** | Topological interlocking idea |
| Iantaffi2025 | Iantaffi C., Leung C.L.A., Maddison G., Bele E., Hocine S., Snell R., Rack A., Meisnar M., Rohr T., Todd I., Lee P.D. (2025). Laser additive manufacturing of lunar regolith simulant: new insights from in situ synchrotron X-ray imaging. Additive Manufacturing 101, 104711. doi:10.1016/j.addma.2025.104711. | Context only: where porosity comes from. No numbers taken. |

## Not found (so given as stated ranges, not single values)

- A measured Poisson's ratio for sintered simulant. Range used: 0.20 to 0.30.
- A measured tensile strength or fracture toughness for conventionally sintered simulant.
- A true (strain-gauged or ultrasonic) Young's modulus. Published values are crosshead compression slopes (5 to 11 GPa), which are too low. Dense basalt (about 92 GPa) is used as an upper bound.
- Specific heat above about 150 C.
- Emissivity of sintered or melted simulant.
- A **measured** plume heat flux at a pad surface. The values used are analysis values from Mount2026 (Table 2). NASA's own Starship plume results are proprietary (Mueller2021).
- The **exposure time** of a pad to the plume during landing. 10 s is assumed, with 2 to 60 s tested.
- The film coefficient away from the plume axis. The core value is used everywhere, which over-states heating further out.
