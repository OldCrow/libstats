# K, cv against yield: summary tables

Time ÷ the cell best over all twelve schedule-wait pairs; geometric mean over the ten row-sizes (worst cell in brackets); then guidedJ cv ÷ yield per cell, low–high. `awk -f summary.awk r*.csv`:

```
== busy 20000
  vec            yield 1.312 (2.62)
  vec            cv    1.325 (2.62)
  guided         yield 1.226 (2.35)
  guided         cv    1.224 (2.25)
  guided/F25r    yield 1.115 (1.37)
  guided/F25r    cv    1.137 (1.41)
  guidedJ        yield 1.236 (2.41)
  guidedJ        cv    1.240 (2.35)
  guidedJ/F25r   yield 1.201 (1.99)
  guidedJ/F25r   cv    1.219 (1.90)
  guidedJ/F50r   yield 1.143 (1.51)
  guidedJ/F50r   cv    1.152 (1.53)
  cv/yield guidedJ: 0.98-1.04
  cv/yield guidedJ/F25r: 0.95-1.29
  cv/yield guidedJ/F50r: 1.00-1.03
== sleep 20000
  vec            yield 1.747 (3.08)
  vec            cv    1.754 (3.09)
  guided         yield 1.094 (1.53)
  guided         cv    1.107 (1.59)
  guided/F25r    yield 1.054 (1.16)
  guided/F25r    cv    1.065 (1.20)
  guidedJ        yield 1.112 (1.68)
  guidedJ        cv    1.148 (1.67)
  guidedJ/F25r   yield 1.098 (1.20)
  guidedJ/F25r   cv    1.114 (1.21)
  guidedJ/F50r   yield 1.121 (1.26)
  guidedJ/F50r   cv    1.139 (1.30)
  cv/yield guidedJ: 0.96-1.17
  cv/yield guidedJ/F25r: 0.90-1.08
  cv/yield guidedJ/F50r: 0.99-1.06
== busy 2000
  vec            yield 1.328 (2.68)
  vec            cv    1.324 (2.64)
  guided         yield 1.219 (2.41)
  guided         cv    1.221 (2.39)
  guided/F25r    yield 1.109 (1.41)
  guided/F25r    cv    1.122 (1.42)
  guidedJ        yield 1.219 (2.43)
  guidedJ        cv    1.228 (2.46)
  guidedJ/F25r   yield 1.190 (1.99)
  guidedJ/F25r   cv    1.226 (2.01)
  guidedJ/F50r   yield 1.132 (1.51)
  guidedJ/F50r   cv    1.138 (1.52)
  cv/yield guidedJ: 1.00-1.02
  cv/yield guidedJ/F25r: 0.99-1.33
  cv/yield guidedJ/F50r: 0.99-1.02
== sleep 2000
  vec            yield 1.760 (3.29)
  vec            cv    1.766 (3.28)
  guided         yield 1.109 (1.51)
  guided         cv    1.140 (1.64)
  guided/F25r    yield 1.029 (1.08)
  guided/F25r    cv    1.061 (1.20)
  guidedJ        yield 1.113 (1.46)
  guidedJ        cv    1.174 (1.70)
  guidedJ/F25r   yield 1.093 (1.20)
  guidedJ/F25r   cv    1.095 (1.18)
  guidedJ/F50r   yield 1.097 (1.21)
  guidedJ/F50r   cv    1.147 (1.23)
  cv/yield guidedJ: 1.00-1.16
  cv/yield guidedJ/F25r: 0.91-1.14
  cv/yield guidedJ/F50r: 1.00-1.19
== busy 0
  vec            yield 2.087 (3.30)
  vec            cv    2.089 (3.24)
  guided         yield 1.058 (1.22)
  guided         cv    1.076 (1.35)
  guided/F25r    yield 1.068 (1.23)
  guided/F25r    cv    1.044 (1.20)
  guidedJ        yield 1.090 (1.40)
  guidedJ        cv    1.123 (1.46)
  guidedJ/F25r   yield 1.080 (1.27)
  guidedJ/F25r   cv    1.130 (1.32)
  guidedJ/F50r   yield 1.182 (1.41)
  guidedJ/F50r   cv    1.212 (1.41)
  cv/yield guidedJ: 0.99-1.08
  cv/yield guidedJ/F25r: 1.00-1.15
  cv/yield guidedJ/F50r: 0.99-1.08
```

guidedJ traces, means of per-call medians over rounds and row-sizes (µs). `awk -F, -f trace.awk trace_*.txt | sort`:

```
busy 0 guidedJ cv                first= 12.3 wait= 11.2 p90=  51.6 max=  372.0 to=0.000 share=0.138 runners=7.6
busy 0 guidedJ yield             first= 10.3 wait= 10.8 p90=  42.0 max=  482.1 to=0.000 share=0.143 runners=7.5
busy 0 guidedJ/F25r cv           first= 12.0 wait= 10.3 p90=  34.8 max=  388.7 to=0.000 share=0.257 runners=5.1
busy 0 guidedJ/F25r yield        first=  9.7 wait=  8.9 p90=  40.5 max=  743.3 to=0.000 share=0.267 runners=5.2
busy 2000 guidedJ cv             first=  8.5 wait= 21.6 p90=  80.8 max=  342.9 to=0.000 share=0.029 runners=6.9
busy 2000 guidedJ yield          first=  7.5 wait= 26.1 p90=  89.5 max=  287.0 to=0.000 share=0.036 runners=6.9
busy 2000 guidedJ/F25r cv        first=  8.8 wait= 23.3 p90=  76.4 max=  323.2 to=0.000 share=0.170 runners=5.1
busy 2000 guidedJ/F25r yield     first=  7.5 wait= 30.5 p90=  84.9 max=  297.5 to=0.000 share=0.163 runners=5.1
busy 20000 guidedJ cv            first= 13.3 wait= 69.1 p90=  86.4 max=  212.2 to=0.000 share=0.098 runners=7.4
busy 20000 guidedJ yield         first=  8.8 wait= 72.9 p90=  94.3 max=  213.6 to=0.000 share=0.072 runners=7.3
busy 20000 guidedJ/F25r cv       first= 14.2 wait= 64.4 p90=  72.9 max=  238.5 to=0.000 share=0.210 runners=5.2
busy 20000 guidedJ/F25r yield    first=  8.6 wait= 65.4 p90=  79.3 max=  211.2 to=0.000 share=0.198 runners=5.2
sleep 2000 guidedJ cv            first= 59.5 wait= 92.7 p90= 166.4 max=  617.2 to=0.000 share=0.083 runners=7.2
sleep 2000 guidedJ yield         first= 43.3 wait= 95.3 p90= 176.3 max=  577.0 to=0.000 share=0.057 runners=7.1
sleep 2000 guidedJ/F25r cv       first= 52.6 wait= 79.4 p90= 144.0 max=  563.2 to=0.000 share=0.247 runners=5.1
sleep 2000 guidedJ/F25r yield    first= 39.6 wait= 81.5 p90= 142.9 max=  920.3 to=0.000 share=0.195 runners=5.1
sleep 20000 guidedJ cv           first= 59.3 wait= 85.5 p90= 144.9 max=  476.3 to=0.000 share=0.101 runners=7.2
sleep 20000 guidedJ yield        first= 45.4 wait= 94.6 p90= 182.9 max=  623.2 to=0.001 share=0.057 runners=7.2
sleep 20000 guidedJ/F25r cv      first= 52.7 wait= 72.2 p90= 106.4 max=  499.7 to=0.000 share=0.263 runners=5.1
sleep 20000 guidedJ/F25r yield   first= 41.0 wait= 75.9 p90= 153.3 max=  619.2 to=0.000 share=0.211 runners=5.1
```
