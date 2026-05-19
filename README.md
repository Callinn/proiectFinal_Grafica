# Proiect Final Grafica

Scenă 3D de tip storybook realizată în Python cu Modern OpenGL.

## Structură

- `main.py` - punctul de intrare
- `engine/` - cameră, mesh-uri, model loader, shader helper și scenă
- `shaders/` - shader-ele GLSL separate
- `models/` - modele `.obj` pentru decor
- `textures/` - texturi `.png` pentru materiale

## Ce include acum

- teren cu textură colorată și normal map
- ciuperci, pomi, iarbă și flori
- lumină ambientală, lumină direcțională și o sursă punctuală animată
- cameră liberă cu mouse și tastele `W/A/S/D/Q/E`
- fallback procedural dacă modelele sau texturile externe nu au fost încă adăugate

## Rulare

```bash
pip install -r requirements.txt
python main.py
```

## Controale

- `W/S` - înainte / înapoi
- `A/D` - stânga / dreapta
- `Q/E` - jos / sus
- mouse - orientarea camerei
- `ESC` - ieșire

## Notă pentru resurse

Poți înlocui fișierele placeholder din `models/` și poți adăuga texturi în `textures/` fără să modifici arhitectura aplicației.
