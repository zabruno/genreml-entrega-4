"""Deja el encabezado del menú así: logo centrado arriba y debajo sólo «GenreML 2026», en letra chica.
Se corre una vez, en la carpeta del proyecto:   python cambiar_marca.py     y después:   python build_app.py"""
import re
from pathlib import Path

ARCHIVO = Path("build_app.py")
s = ARCHIVO.read_text(encoding="utf-8")
cambios = [
    ("el estilo de nav .marca", r"nav \.marca\{[^}]*\}",
     "nav .marca{display:flex;flex-direction:column;align-items:center;text-align:center;gap:6px;margin:0 0 22px}"),
    ("el estilo del logo (nav .marca svg)", r"nav \.marca svg\{[^}]*\}", "nav .marca svg{width:56px;height:56px;flex:none}"),
    ("el estilo del texto (nav .marca p)", r"nav \.marca p\{[^}]*\}",
     "nav .marca p{margin:0;font-size:12.5px;font-weight:600;letter-spacing:.03em;color:var(--tinta)}"),
    ("el texto del encabezado", r'(<div class="marca">\$logo)<p>.*?</p>', r"\1<p>GenreML 2026</p>"),
]
for nombre, patron, nuevo in cambios:
    s, n = re.subn(patron, nuevo, s, count=1, flags=re.S)
    if n != 1:
        raise SystemExit(f"No encontré {nombre} en build_app.py, no se cambió nada. ¿Ya corriste agregar_logo.py? Mandame una captura.")
ARCHIVO.write_text(s, encoding="utf-8")
print("Listo. Ahora corré  python build_app.py")
