# kcalcv – Kalorien aus Essensfotos

HSLU CVAI Homework (HS26). Frage: **Wie genau schätzen Vision-LLMs (Claude, GPT) Kalorien aus
einem Foto, und schlägt sie ein kleines CNN, das zusätzlich Segmentierung und Tiefe nutzt?**

Pipeline:

1. **Daten:** [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k)
   (Google, CVPR 2021, CC BY 4.0): 3'490 Teller mit Foto von oben, Tiefenbild und gewogenen
   Zutaten. Wir laden nur Foto + Tiefe (2.1 GB), nicht die Videos (178 GB).
2. **Segmentierung ohne Training** (`depth.py`): weisser Teller per HSV, Tisch und Teller per
   Tiefe, Tellerebene per robuster Ebenen-Anpassung, Essen = nicht-weiss oder deutlich über
   dem Teller. Daraus Essensfläche und Volumen (ml) mit der Kamerageometrie aus dem Paper.
3. **CNN** (`model.py`, ResNet-50, ImageNet-vortrainiert) in vier Varianten wie Tabelle 3
   im Paper: nur Foto, Foto + Höhenkarte als 4. Kanal, Foto + Volumen, beides.
4. **Vision-LLMs** (`llm_claude.py`, `llm_openai.py`, `llm_deepseek.py`) auf denselben Testgerichten.
5. **Eigene Gerichte**: Handyfoto + Küchenwaage, alle Schätzer im Vergleich.
6. **Demo** (Gradio): Publikum schätzt, Modelle schätzen, dann «Auflösen».

## Setup

```bash
uv sync
uv run kcalcv download      # ~2.1 GB, setzt bei Abbruch fort
uv run kcalcv features      # Segmentierung + Cache, ~3 min
uv run kcalcv train         # alle 4 Varianten, ~20 min auf der RTX 2000
uv run kcalcv report        # Tabelle in runs/report.md
```

Resultate (`runs/`) und Kennzahlen der Modelle (`models/*_metrics.json`, `*_test.csv`) sind im
Git. Daten und trainierte Gewichte sind zu gross dafür und hängen am
[Release v1.0](https://github.com/Elias-Martinelli/cvai/releases/tag/v1.0).

### Abkürzung: alles herunterladen statt neu rechnen

Spart Download, Feature-Berechnung und Training. Im Projektordner:

```bash
gh release download v1.0 --repo Elias-Martinelli/cvai --dir release
for f in release/*.zip; do unzip -q -o "$f"; done
uv sync
uv run kcalcv report        # sofort, ohne Training
uv run kcalcv demo          # Demo mit den trainierten Modellen
```

Ohne `gh`: die fünf ZIP-Dateien im Release im Browser laden und im Projektordner entpacken.

| Datei | Inhalt | Grösse |
|---|---|---:|
| `models.zip` | `models/*.pt`, vier trainierte ResNet-50 | 350 MB |
| `cache.zip` | `data/cache/`, Segmentierung + Features (ersetzt `features`) | 384 MB |
| `nutrition5k_part1.zip`, `_part2.zip` | `data/n5k/`, Fotos + Tiefe von oben | 2 × 1 GB |
| `nutritionverse_real.zip` | `data/nvreal/`, Handyfotos für den externen Test | 1.1 GB |

Lizenzen: Nutrition5k (Thames et al., Google Research, CC BY 4.0) und NutritionVerse-Real
(Kaggle `nutritionverse/nutritionverse-real`, CC BY 4.0), unverändert weitergegeben.

## LLM-Zugang (kostet Geld)

Claude: Browser-Anmeldung mit `ant auth login` (falls die `ant`-CLI installiert ist) oder
einen API-Key aus der Claude Console als `ANTHROPIC_API_KEY` setzen.
OpenAI: `OPENAI_API_KEY` und `KCALCV_OPENAI_MODEL` setzen (Modell-ID nach Wahl).
DeepSeek: `DEEPSEEK_API_KEY` von [platform.deepseek.com](https://platform.deepseek.com/api_keys)
setzen. Standardmodell ist `deepseek-flash`, das einzige DeepSeek-Modell mit Bildeingabe
(`deepseek-v4-pro` nimmt keine Bilder). Alles kann in eine `.env` im Projektordner (ist in
`.gitignore`):

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
KCALCV_OPENAI_MODEL=...
DEEPSEEK_API_KEY=...
# optional, Standard ist claude-opus-5-5:
# KCALCV_CLAUDE_MODEL=claude-opus-5-5
```

Antworten werden in `runs/llm_cache.jsonl` gespeichert; ein zweiter Lauf kostet nichts.
Claude läuft mit serverseitigem Fallback: Lehnt ein Sicherheitsfilter ab, antwortet ein
anderes Modell im selben Aufruf.

```bash
uv run kcalcv llm-bench claude --limit 100              # 100 Testgerichte
uv run kcalcv llm-bench claude --limit 100 --with-mass  # Gewicht wird verraten: hilft das?
uv run kcalcv llm-bench openai --limit 100
uv run kcalcv llm-bench deepseek --limit 100
uv run kcalcv report
```

## Eigene Gerichte testen

```bash
uv run kcalcv own-init   # legt data/own/photos/ und data/own/dishes.csv an
```

Pro Gericht:

1. Teller leer wiegen, dann mit Essen wiegen → Essensgewicht in g.
2. Kalorien ausrechnen: Zutaten einzeln wiegen und mit Nährwertangaben (Verpackung,
   [naehrwertdaten.ch](https://naehrwertdaten.ch)) multiplizieren. Fertigprodukte: Packungsangabe.
3. Foto **senkrecht von oben**, ca. 40 cm Abstand, ganzer Teller im Bild, heller Teller,
   kein Blitz. So sieht es aus wie Nutrition5k.
4. Foto nach `data/own/photos/` kopieren (JPEG, PNG oder iPhone-HEIC) und eine Zeile in
   `data/own/dishes.csv` eintragen:

```
image,name,mass_g,kcal,notes
pasta.jpg,Pasta Bolognese,420,610,Mensa HSLU
```

Dann:

```bash
uv run kcalcv own                                       # nur CNN (gratis)
uv run kcalcv own --providers claude openai deepseek    # plus LLMs
```

Ergebnis: Tabelle im Terminal und `runs/own_results.csv`. Das CNN sieht bei Handyfotos nur
das Foto (keine Tiefe), also die Variante `rgb`.

## Externer Test: NutritionVerse-Real

[NutritionVerse-Real](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real):
889 iPhone-Fotos von 225 gewogenen Gerichten, nie im Training gesehen. Download braucht ein
Kaggle-Konto; das ZIP nach `data/nvreal/` entpacken. Dann:

```bash
uv run kcalcv nvreal                                  # nur CNN (gratis), ~3 min
uv run kcalcv nvreal --providers claude --limit 50    # plus LLM, kostet Geld
```

Ergebnis: `runs/nvreal_summary.csv` und `runs/nvreal_dishes.csv`. `in_train_range` sind nur
Gerichte bis zum 99-%-Quantil der Nutrition5k-Trainingskalorien.

### Einzelnes Lebensmittel oder ganzes Gericht?

Vergleicht CNN und ein LLM nach Anzahl Zutaten (Nutrition5k) bzw. Lebensmittel-Sorten
(NutritionVerse), auf genau den Gerichten, die das LLM gesehen hat. Braucht die Resultate von
`llm-bench <provider>` und `nvreal --providers <provider>`, kostet selbst nichts:

```bash
uv run kcalcv complexity deepseek   # runs/deepseek_by_complexity.csv und .png
```

Stand 17.12.2026 mit DeepSeek (`deepseek-flash`, 199 Labor- und 225 Handyfotos): Im Labor ist
das CNN besser (18 % gegen 36 % Fehler), auf Handyfotos DeepSeek (74 % gegen 54 %). Auf
Handyfotos steigt der Median-Fehler von DeepSeek von 26 % (eine Sorte) auf 38 % (vier und mehr).

## Grad-CAM: wohin schaut das CNN?

```bash
uv run kcalcv gradcam            # Variante rgb; mehrere: gradcam rgb rgbd
```

Schreibt `runs/gradcam_<variante>.png` (4 beste und 4 schlechteste Testgerichte, Foto und
Heatmap), `.csv` pro Gericht und `.json` mit der Kennzahl «Anteil der Heatmap auf dem Essen»
im Vergleich zum Flächenanteil des Essens (Essensmaske aus der Tiefen-Segmentierung).

## Demo

```bash
uv run kcalcv demo                      # nur CNN
uv run kcalcv demo --providers claude   # mit Claude
```

Öffnet http://127.0.0.1:7860. Tab «Testgericht»: Gericht wählen → «Schätzen» zeigt Foto,
Segmentierung, Höhenkarte und alle Schätzungen → «Auflösen» zeigt die gemessenen Kalorien.
Tab «Eigenes Foto»: Upload oder Webcam. Tipp: LLM-Antworten vorher einmal abrufen (Cache),
dann ist die Live-Demo schnell und ohne Netzrisiko.

Fürs Publikum mit dem Handy: `uv run kcalcv demo --share` erzeugt einen öffentlichen
`*.gradio.live`-Link (bis zu 1 Woche gültig, läuft über deinen Laptop). Als QR-Code auf eine
Folie, dann fotografieren alle direkt aus dem Browser. Wer den Link hat, kann Fotos hochladen
und mit `--providers` deine API-Kosten auslösen, also nach der Präsentation beenden.

## Präsentation

[`docs/presentation.pptx`](docs/presentation.pptx): 20 Folien (CVAI HS26) mit Sprechernotizen.
Die Folien sind Bilder; der QR-Code auf der Demo-Folie zeigt auf einen `gradio.live`-Link,
der nach höchstens einer Woche abläuft.

## Referenzwerte (Nutrition5k-Paper, Testset)

Achtung beim Vergleich: Das 2D-Modell im Paper nutzt Videobilder **von der Seite**
(jedes 5. Frame), unsere Variante `rgb` das Foto **von oben**.

| Methode | MAE kcal | % vom Mittelwert |
|---|---:|---:|
| immer den Mittelwert raten | 150.8 | 60.2 |
| 2D, nur Foto (Seitenansicht) | 70.6 | 26.1 |
| Tiefe als 4. Kanal | 47.6 | 18.8 |
| Volumen als Zusatz | 41.3 | 16.5 |
| Menschen ohne Fachwissen | | 53 |
| Ernährungsfachleute | | 41 |

## Entwicklung

```bash
uv run pytest
ruff format . && ruff check .
```

Quelle der Daten: Thames et al., *Nutrition5k: Towards Automatic Nutritional Understanding of
Generic Food*, CVPR 2021. Eine Tiefendatei ist im Original leer (`dish_1564159636`) und wird
übersprungen.
