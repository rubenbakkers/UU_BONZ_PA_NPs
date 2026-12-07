# MFC1: gemotoriseerde fijnfocus en autofocus

Scripts om de Thorlabs MFC1 (een motor op de fijnfocusknop van de microscoop) vanuit Python te bewegen en er een autofocus mee te doen. Zolang de MFC1 nog niet op de microscoop zit, beweegt de motor echt, maar is de EM-CCD gesimuleerd met echte EM-CCD-beelden van de emissiespot.

## Benodigd

- Python met NumPy, SciPy en Matplotlib (`requirements.txt` in de hoofdmap), plus `pylablib` en `pyserial` voor de motor: `python -m pip install pylablib pyserial`.
- De MFC1-software van Thorlabs (map `MFC1_v2.4`). `mfc1.py` leest daaruit `bin\x64\ZStepperSettings.xml` voor het aantal µm per stap (0,019305 mm / 3200 = 6,03 nm per microstap). Hij zoekt eerst in deze map en dan in `~/Downloads/MFC1_v2.4`. Staat de map ergens anders, zet dan `MFC1_FOLDER` in `mfc1_settings.py`.
- De 24 V-voeding aan en de USB-kabel erin. ZStepper Control moet dicht zijn: er kan maar één programma tegelijk op de COM-poort.

## Scripts

| Bestand | Wat |
| --- | --- |
| [`mfc1.py`](mfc1.py) | De MFC1 via TMCL (de Trinamic-driver van pylablib, niet ThorZStepper.dll). Elke beweging wordt eerst tegen de veiligheidsgrenzen gecontroleerd. Met `MFC1(fake=True)` krijg je een nepmotor om scripts overal te proberen. |
| [`mfc1_settings.py`](mfc1_settings.py) | De veiligheidsgrenzen (`MOUNTED`, `TOWARD_SAMPLE`, `MAX_TOWARD_UM`, ...). Pas ze alleen hier aan en lees eerst de tekst bovenin. |
| [`mfc1_find_port.py`](mfc1_find_port.py) | Vindt zelf de COM-poort van de MFC1 (USB-ID 2A3C:0100) en controleert die met één onschuldige TMCL-vraag. Andere COM-poorten worden niet geopend. |
| [`mfc1_move_test.py`](mfc1_move_test.py) | Laat de motor zichtbaar bewegen. Op de microscoop vind je hiermee welke kant "naar het sample" is. |
| [`mfc1_autofocus.py`](mfc1_autofocus.py) | Autofocus: scant z en zoekt de stand waarin de emissiespot op de EM-CCD het helderst is. |
| `sim_emccd_spots_20261130_BdJ1.npz` | 44 echte EM-CCD-uitsneden (64 × 64 px, EM-gain 0, dark afgetrokken, 2 s) van de emissiespot van 30-11-2026: BdJ1, 1060 nm, de `spots.npz` van `07_emission`. Hiermee simuleert de autofocus de camera. |

Draai de scripts cel voor cel met Shift+Enter, of in zijn geheel met `python mfc1_autofocus.py`. Met `FAKE_MOTOR = True` (of `FAKE = True` in de bewegingstest) heb je geen MFC1 nodig.

## Veiligheid

Het objectief mag nooit tegen het sample komen. De MFC1 heeft geen encoder en geen krachtsensor: hij telt alleen zijn eigen stappen. De enige bescherming zijn de grenzen in `mfc1_settings.py`. Elke beweging daarbuiten wordt geweigerd voordat er iets beweegt. De eerste keer op de microscoop zet je `MOUNTED = True` en laat je `TOWARD_SAMPLE = None` staan. Zoek dan met `mfc1_move_test.py` de richting naar het sample. Hoe dat gaat, staat bovenin `mfc1_settings.py`.

## De autofocus en de gesimuleerde EM-CCD

- **Camera:** de EM-CCD is een Andor iXon 888 met 0,13 µm per pixel op het sample. De emissiespot is in focus ongeveer 1,4 µm breed (FWHM), ofwel ~10,5 px.
- **Simulatie:** de echte spot uit het `.npz`-bestand wordt onscherp gemaakt met de optiek van de opstelling:
  - laserspot 0,53 µm FWHM bij 1060 nm (`04_spot`), dus een Rayleigh-lengte van 0,6 µm;
  - emissie ∝ I^4,3, gemeten in die run: 2,3 × de intensiteit gaf 36 × de APD-telsnelheid;
  - NA 0,9 (aangenomen; staat niet in `settings_v2`);
  - de ruis van de echte uitsneden: 15,6 counts per pixel.

  In focus geeft de simulatie dezelfde spot als de meting: 10,65 tegen 10,51 px FWHM.
- **Waarom de helderheid:** buiten focus wordt de laserspot op het sample groter en de intensiteit lager. De PA-emissie zakt daardoor veel sneller: op 0,29 µm buiten focus is hij gehalveerd en na ~1 µm is de spot weg. De autofocus zoekt daarom het helderste punt (dat meet de APD ook) in kleine stappen: grof ±5 µm in stappen van 0,3 µm, fijn ±0,6 µm in stappen van 0,1 µm. Stel eerst met het oog scherp, tot op een paar µm.
- **Uitvoer:** een figuur en een CSV in `autofocus_results/` (niet in git).
- **Getest:** met de nepmotor lag de gevonden focus binnen 0,002 µm van de echte focus. Ligt de focus net voorbij de scan, dan schuift de scan op. Ligt hij ver buiten de scan, dan kiest het script niets en gaat het terug naar de start.
- **Nog niet gedaan:** `CAMERA = "emccd"`, dus echte EM-CCD-frames (EM-gain 0, dark eraf, een ROI rond de spot, zoals de focuscheck van `07_emission`).
