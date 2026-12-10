"""Agrega el logo (robot con auriculares y nota musical) a build_app.py: en el encabezado del menú y como ícono de la pestaña.
Se corre UNA vez, parado en la carpeta del proyecto:   python agregar_logo.py
Después:   python build_app.py"""
import re
from pathlib import Path

ARCHIVO = Path("build_app.py")
s = ARCHIVO.read_text(encoding="utf-8")
if "LOGO_SVG" in s:
    raise SystemExit("build_app.py ya tiene el logo: no se cambió nada.")
if "PAGINA = Template(" not in s:
    raise SystemExit("No encontré 'PAGINA = Template(' en build_app.py: ¿estás en la carpeta del proyecto?")

LOGO = '''LOGO_SVG = (
    '<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Robot con auriculares y una nota musical">'
    '<rect x="6" y="34" width="7" height="14" rx="3" fill="#d95926"/><rect x="51" y="34" width="7" height="14" rx="3" fill="#d95926"/>'
    '<rect x="12" y="26" width="40" height="28" rx="8" fill="#2a78d6"/>'
    '<circle cx="26" cy="38" r="4.2" fill="#fff"/><circle cx="38" cy="38" r="4.2" fill="#fff"/>'
    '<circle cx="27" cy="38" r="1.8" fill="#1a1a1a"/><circle cx="39" cy="38" r="1.8" fill="#1a1a1a"/>'
    '<rect x="22" y="46.5" width="3" height="4" rx="1.5" fill="#fff"/><rect x="27" y="44.5" width="3" height="8" rx="1.5" fill="#fff"/>'
    '<rect x="32" y="46" width="3" height="5" rx="1.5" fill="#fff"/><rect x="37" y="44.5" width="3" height="8" rx="1.5" fill="#fff"/>'
    '<rect x="42" y="46.5" width="3" height="4" rx="1.5" fill="#fff"/>'
    '<ellipse cx="28" cy="21" rx="6" ry="4.2" transform="rotate(-20 28 21)" fill="#1a1a1a"/>'
    '<line x1="33.2" y1="20" x2="33.2" y2="4" stroke="#1a1a1a" stroke-width="2.6" stroke-linecap="round"/>'
    '<path d="M33.2 4 C41 6 43 11 41 17" fill="none" stroke="#1a1a1a" stroke-width="2.6" stroke-linecap="round"/></svg>')
from urllib.parse import quote   # el ícono de la pestaña lleva el mismo dibujo sobre un fondo blanco, para que se vea en modo oscuro
FAVICON = "data:image/svg+xml," + quote(LOGO_SVG.replace(">", '><rect width="64" height="64" rx="14" fill="#fff"/>', 1))

'''

# Se trabaja sólo desde 'PAGINA = Template(' hacia abajo (la plantilla de la página y su substitute). Cada cambio busca un patrón,
# no un texto exacto, así que sirve aunque hayas editado los textos del menú o del título.
i = s.index("PAGINA = Template(")
antes, plantilla = s[:i], s[i:]
cambios = [
    ("el estilo del menú (nav .marca)", r"nav \.marca\{[^}]*\}",
     "nav .marca{display:flex;align-items:center;gap:10px;margin:0 0 22px}nav .marca svg{width:46px;height:46px;flex:none}"
     "nav .marca p{margin:0;font-size:13px;line-height:1.35;color:var(--gris)}"),
    ("el encabezado del menú (<nav><p class=\"marca\">)", r'<nav>\s*<p class="marca">(.*?)</p>',
     lambda m: '<nav><div class="marca">$logo<p>' + m.group(1) + "</p></div>"),
    ("el título de la pestaña (</title>)", r"</title>", '</title>\n<link rel="icon" href="$favicon">'),
    ("la llamada .substitute( de la plantilla", r"\.(safe_)?substitute\(", r".\1substitute(logo=LOGO_SVG, favicon=FAVICON, "),
]
for nombre, patron, nuevo in cambios:
    plantilla, n = re.subn(patron, nuevo, plantilla, count=1, flags=re.S)
    if n != 1:
        pistas = [l.strip()[:110] for l in plantilla.splitlines() if "substitute" in l or "PAGINA" in l][:6]
        raise SystemExit(f"No encontré {nombre} en build_app.py, no se cambió nada. Mandame una captura de este mensaje:\n  " + "\n  ".join(pistas))
ARCHIVO.write_text(antes + LOGO + plantilla, encoding="utf-8")
print("Listo: logo agregado. Ahora corré  python build_app.py")
