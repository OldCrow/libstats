cells: 576, BitIdentical=0: 0

QoS read back at exit, per configuration:

- `base`: caller_reads=interactive worker_reads=default|default|default|default|default|default|default|default workgroup_join_failures=0
- `wqI`: caller_reads=interactive worker_reads=interactive|interactive|interactive|interactive|interactive|interactive|interactive|interactive workgroup_join_failures=0
- `wqN`: caller_reads=interactive worker_reads=initiated|initiated|initiated|initiated|initiated|initiated|initiated|initiated workgroup_join_failures=0
- `wqU`: caller_reads=interactive worker_reads=utility|utility|utility|utility|utility|utility|utility|utility workgroup_join_failures=0
- `cqD`: caller_reads=default worker_reads=default|default|default|default|default|default|default|default workgroup_join_failures=0
- `cqDwqI`: caller_reads=default worker_reads=interactive|interactive|interactive|interactive|interactive|interactive|interactive|interactive workgroup_join_failures=0
- `wg`: caller_reads=interactive worker_reads=default|default|default|default|default|default|default|default workgroup_join_failures=0
- `wgwqI`: caller_reads=interactive worker_reads=interactive|interactive|interactive|interactive|interactive|interactive|interactive|interactive workgroup_join_failures=0

### GammaCDF 20,000, busy gap 20 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 293.9 (294-294) | 63.2 (63-63) | 63.5 (63-64) | 27% / 0% | 27% / 0% |
| `wqI` workers interactive | 293.2 (293-293) | 64.0 (63-65) | 62.9 (63-63) | 26% / 0% | 27% / 0% |
| `wqN` workers initiated | 294.3 (293-296) | 63.7 (63-64) | 63.2 (63-64) | 27% / 0% | 27% / 0% |
| `wqU` workers utility | 293.6 (294-294) | 63.8 (64-64) | 64.0 (63-65) | 27% / 0% | 26% / 0% |
| `cqD` caller default | 294.2 (294-295) | 63.0 (63-63) | 63.2 (63-63) | 27% / 0% | 27% / 0% |
| `cqDwqI` caller default, workers interactive | 293.2 (293-294) | 63.5 (63-64) | 63.3 (63-63) | 26% / 0% | 27% / 0% |
| `wg` parallel workgroup | 293.2 (293-294) | 63.2 (63-63) | 63.6 (63-64) | 27% / 0% | 27% / 0% |
| `wgwqI` workgroup, workers interactive | 293.9 (294-294) | 63.3 (63-63) | 63.4 (63-63) | 27% / 0% | 27% / 0% |

### GammaCDF 20,000, sleep gap 2 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 321.2 (308-334) | 101.5 (82-121) | 104.6 (86-123) | 41% / 20% | 40% / 17% |
| `wqI` workers interactive | 341.5 (338-345) | 99.7 (76-123) | 122.4 (122-123) | 40% / 19% | 51% / 9% |
| `wqN` workers initiated | 323.0 (301-345) | 106.2 (83-129) | 101.3 (97-106) | 41% / 19% | 40% / 24% |
| `wqU` workers utility | 309.1 (304-314) | 91.0 (87-95) | 124.9 (122-128) | 33% / 22% | 49% / 11% |
| `cqD` caller default | 324.2 (304-345) | 132.4 (132-133) | 108.4 (93-123) | 52% / 10% | 44% / 18% |
| `cqDwqI` caller default, workers interactive | 320.1 (301-339) | 108.7 (93-124) | 110.2 (89-132) | 44% / 13% | 43% / 14% |
| `wg` parallel workgroup | 323.9 (303-345) | 104.5 (82-127) | 122.1 (121-123) | 41% / 13% | 50% / 8% |
| `wgwqI` workgroup, workers interactive | 344.8 (345-345) | 131.5 (131-132) | 128.2 (126-130) | 50% / 2% | 51% / 2% |

### GammaCDF 20,000, sleep gap 20 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 509.0 (486-532) | 329.7 (328-332) | 342.3 (341-343) | 100% / 93% | 100% / 95% |
| `wqI` workers interactive | 821.5 (815-828) | 344.7 (343-347) | 348.5 (347-350) | 98% / 95% | 100% / 91% |
| `wqN` workers initiated | 761.5 (719-804) | 350.5 (338-363) | 345.6 (344-347) | 99% / 95% | 100% / 97% |
| `wqU` workers utility | 649.6 (482-817) | 351.9 (336-368) | 347.0 (347-347) | 97% / 100% | 100% / 100% |
| `cqD` caller default | 536.1 (488-584) | 344.5 (339-350) | 339.0 (338-340) | 96% / 95% | 100% / 85% |
| `cqDwqI` caller default, workers interactive | 587.3 (566-609) | 335.3 (322-348) | 332.2 (325-340) | 98% / 95% | 96% / 83% |
| `wg` parallel workgroup | 820.0 (813-827) | 333.5 (327-340) | 328.2 (311-346) | 100% / 91% | 100% / 95% |
| `wgwqI` workgroup, workers interactive | 829.2 (817-841) | 333.6 (324-343) | 319.8 (314-326) | 100% / 86% | 99% / 91% |

### GammaCDF 20,000, busy gap 0 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 293.6 (293-294) | 62.2 (62-62) | 62.3 (62-62) | 28% / 0% | 28% / 0% |
| `wqI` workers interactive | 293.5 (293-294) | 62.2 (62-62) | 62.8 (62-63) | 28% / 0% | 27% / 0% |
| `wqN` workers initiated | 294.4 (293-295) | 62.8 (63-63) | 62.1 (62-62) | 27% / 0% | 28% / 0% |
| `wqU` workers utility | 293.0 (293-294) | 62.5 (62-63) | 63.0 (62-64) | 28% / 0% | 28% / 0% |
| `cqD` caller default | 292.8 (293-293) | 62.3 (62-62) | 62.3 (62-62) | 28% / 0% | 28% / 0% |
| `cqDwqI` caller default, workers interactive | 295.5 (292-299) | 63.2 (62-64) | 62.4 (62-63) | 27% / 0% | 28% / 0% |
| `wg` parallel workgroup | 298.2 (293-303) | 62.7 (62-63) | 62.3 (62-62) | 28% / 0% | 28% / 0% |
| `wgwqI` workgroup, workers interactive | 294.0 (293-295) | 62.2 (62-62) | 62.1 (62-62) | 28% / 0% | 28% / 0% |

### LogNormal 10,000, busy gap 20 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 4.0 (4-4) | 8.1 (8-8) | 8.4 (8-9) | 7% / 0% | 8% / 0% |
| `wqI` workers interactive | 4.0 (4-4) | 7.9 (8-8) | 8.4 (8-8) | 8% / 0% | 7% / 0% |
| `wqN` workers initiated | 4.0 (4-4) | 8.3 (8-9) | 8.4 (8-8) | 8% / 0% | 8% / 0% |
| `wqU` workers utility | 3.9 (4-4) | 6.7 (7-7) | 6.4 (6-7) | 0% / 0% | 0% / 0% |
| `cqD` caller default | 4.0 (4-4) | 7.9 (8-8) | 7.4 (7-8) | 8% / 0% | 15% / 0% |
| `cqDwqI` caller default, workers interactive | 4.0 (4-4) | 6.9 (7-7) | 7.8 (7-8) | 12% / 0% | 7% / 0% |
| `wg` parallel workgroup | 4.0 (4-4) | 8.0 (8-8) | 8.4 (8-9) | 8% / 0% | 8% / 0% |
| `wgwqI` workgroup, workers interactive | 4.0 (4-4) | 8.0 (8-8) | 8.4 (8-8) | 8% / 0% | 8% / 0% |

### LogNormal 10,000, sleep gap 2 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 32.0 (32-32) | 14.8 (15-15) | 15.4 (15-15) | 100% / 100% | 100% / 100% |
| `wqI` workers interactive | 32.0 (32-32) | 15.2 (15-15) | 16.4 (16-17) | 100% / 100% | 100% / 100% |
| `wqN` workers initiated | 32.1 (32-32) | 14.9 (15-15) | 15.9 (16-16) | 100% / 92% | 100% / 100% |
| `wqU` workers utility | 32.1 (32-32) | 15.0 (15-15) | 15.4 (15-15) | 100% / 100% | 100% / 100% |
| `cqD` caller default | 32.0 (32-32) | 14.8 (15-15) | 16.0 (16-16) | 100% / 100% | 100% / 100% |
| `cqDwqI` caller default, workers interactive | 32.2 (32-32) | 14.9 (15-15) | 15.7 (16-16) | 100% / 100% | 100% / 100% |
| `wg` parallel workgroup | 32.1 (32-32) | 15.0 (15-15) | 15.6 (16-16) | 100% / 99% | 100% / 100% |
| `wgwqI` workgroup, workers interactive | 32.0 (32-32) | 14.8 (15-15) | 16.3 (16-17) | 100% / 95% | 100% / 100% |

### LogNormal 10,000, sleep gap 20 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 32.6 (33-33) | 17.6 (18-18) | 18.6 (18-19) | 100% / 100% | 100% / 94% |
| `wqI` workers interactive | 33.4 (33-34) | 17.9 (16-19) | 17.8 (18-18) | 100% / 99% | 100% / 99% |
| `wqN` workers initiated | 32.8 (33-33) | 17.2 (17-17) | 18.9 (19-19) | 100% / 100% | 100% / 100% |
| `wqU` workers utility | 32.8 (32-33) | 18.3 (18-18) | 20.7 (21-21) | 100% / 97% | 100% / 100% |
| `cqD` caller default | 32.9 (33-33) | 18.3 (17-20) | 18.7 (18-19) | 100% / 97% | 100% / 100% |
| `cqDwqI` caller default, workers interactive | 32.8 (33-33) | 17.5 (17-18) | 18.7 (18-20) | 100% / 100% | 100% / 100% |
| `wg` parallel workgroup | 33.6 (33-34) | 18.4 (18-19) | 17.4 (17-18) | 100% / 99% | 100% / 100% |
| `wgwqI` workgroup, workers interactive | 32.8 (33-33) | 17.3 (17-18) | 19.4 (19-19) | 100% / 100% | 100% / 100% |

### LogNormal 10,000, busy gap 0 ms

| Config | vec | guided | guidedNC | guided on E / calls start on E | guidedNC on E / calls start on E |
|---|---|---|---|---|---|
| `base` as shipped (workers default, caller interactive) | 3.9 (4-4) | 4.0 (4-4) | 4.3 (4-4) | 3% / 0% | 5% / 0% |
| `wqI` workers interactive | 3.9 (4-4) | 4.1 (4-4) | 4.3 (4-5) | 5% / 0% | 7% / 0% |
| `wqN` workers initiated | 3.9 (4-4) | 4.0 (4-4) | 4.3 (4-4) | 4% / 0% | 5% / 0% |
| `wqU` workers utility | 3.9 (4-4) | 3.9 (4-4) | 4.2 (4-4) | 4% / 0% | 5% / 0% |
| `cqD` caller default | 3.9 (4-4) | 4.0 (4-4) | 4.3 (4-4) | 5% / 0% | 5% / 1% |
| `cqDwqI` caller default, workers interactive | 3.9 (4-4) | 4.0 (4-4) | 4.3 (4-4) | 5% / 0% | 5% / 0% |
| `wg` parallel workgroup | 3.9 (4-4) | 4.0 (4-4) | 4.3 (4-4) | 4% / 0% | 5% / 0% |
| `wgwqI` workgroup, workers interactive | 3.9 (4-4) | 4.0 (4-4) | 4.4 (4-4) | 4% / 0% | 5% / 0% |
