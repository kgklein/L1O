# L1 Observatory

L1O helps you work with spacecraft near Sun–Earth L1: retrieve spacecraft
positions, compare their configuration at a common time, and fetch magnetic-field
observations for analysis. The Python package and command-line tool are named
`l1obs`.

## Current capabilities

| Capability | Spacecraft | Available interface |
| --- | --- | --- |
| SSCWeb ephemerides and common-time configurations | Wind, ACE, DSCOVR, Aditya-L1, IMAP, SOLAR-1 | Python retrieval and configuration plotting; `l1obs positions` |
| Native-cadence GSE magnetic-field data | Wind, ACE, DSCOVR, IMAP, SOLAR-1, Aditya-L1 | Shared magnetic retrieval: CDAWeb, NOAA/NCEI, and local PRADAN Level-2 files |
| Native proton plasma moments | Wind, ACE, IMAP, DSCOVR | CDAWeb and NOAA/NCEI retrieval, native Parquet preparation and frame-separated diagnostic plots |
| Legacy plasma paths | DSCOVR, SOHO | Unnormalized retrieval; current-client limitations remain |

Aditya-L1 reads already-downloaded ISRO/ISSDC PRADAN Level-2 MAG files; automated
PRADAN authentication and downloading are not implemented.

Configured spacecraft do not guarantee archive coverage for a particular date.
ACE H0 plasma currently ends in July 2024; April 2026 has Wind and IMAP plasma,
with IMAP fit-quality gaps and no IMAP GSE velocity. [DSCOVR FC](audits/plasma_dscovr.md) supplies screened vectors but no approved April 1 density. The complete
hourly timeseries command still depends on legacy DSCOVR/SOHO paths. Use native
preparation or direct magnetic retrieval for those respective products. See [Input and Output](io.md) for these limits
and export requirements.

## Using L1O

- [Getting Started](getting-started.md): install the package and retrieve your first products.
- [Input and Output](io.md): choose the existing Python calls or CLI commands.
- [Data Products](data-products.md): understand columns, units, coordinates, cadence, and missing data.
