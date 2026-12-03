# -*- coding: utf-8 -*-
"""Coordinates of the two samplers and of the INMET stations drawn on the maps.
Samplers: coordinates supplied by the author team. INMET 83842 and A807 share the Centro Politecnico site; B806 is at Embrapa Florestas, Colombo
(Fritzsons et al., 2023)."""
SITES = {"UFPR": {"name": "Centro Politécnico (UFPR), Hirst sampler 2018 and 2023–24", "lat": -25.45052, "lon": -49.23250},
         "HC": {"name": "Hospital de Clínicas, Durham sampler 1981–82", "lat": -25.42319, "lon": -49.26223}}
STATIONS = {"83842": {"name": "INMET 83842 (conventional, 1911–2021) and A807 (automatic, since 2003), Centro Politécnico", "lat": -25.4486111, "lon": -49.2305555, "label": "INMET 83842 / A807", "offset": (7, -9)},
            "B806": {"name": "INMET B806 Colombo (automatic, since 2016), Embrapa Florestas", "lat": -25.3232, "lon": -49.1577, "label": "INMET B806 Colombo", "offset": (6, 4)}}
