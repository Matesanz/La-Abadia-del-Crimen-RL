"""Fusiona dos redes de desde_cero.py en una hija nueva, que aprende de lo que hicieron las dos.

    uv run ejemplos/fusiona.py --tiempo modelos/desde-cero/g1-tiempo --pistas modelos/desde-cero/g1-pistas --nombre g1-hija

No mezcla pesos: la hija empieza sin saber nada. De la red de tiempo copia cómo juega, jugando ella misma y preguntándole
qué haría en cada sitio (DAgger, Ross et al. 2011). De las dos copia además los tramos que acabaron en premio; los de pistas
mandan cuando no están de acuerdo. Después conviene seguir practicando con desde_cero.py --motivo juego.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from desde_cero import ESTADO, JUGANDO, LADO, Archivo, Logros, Partidas, Red, carga_red


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tiempo", type=Path, required=True)
    p.add_argument("--pistas", type=Path, required=True)
    p.add_argument("--red", default="media.pt", help="qué versión de la de tiempo se copia: red.pt, media.pt o mejor.pt")
    p.add_argument("--temperatura", type=float, default=0.7, help="por debajo de 1, copia a la de tiempo jugando más segura")
    p.add_argument("--nombre", required=True)
    p.add_argument("--minutos", type=float, default=15)
    p.add_argument("--partidas", type=int, default=80)
    p.add_argument("--continuadas", type=float, default=0.5)
    p.add_argument("--peso-pistas", type=float, default=1.0)
    p.add_argument("--dispositivo", default="cuda")
    p.add_argument("--carpeta", type=Path, default=Path("modelos/desde-cero"))
    a = p.parse_args()
    salida, d, n = a.carpeta / a.nombre, a.dispositivo, a.partidas
    if (salida / "red.pt").exists():
        raise SystemExit(f"Ya existe {salida}")
    salida.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)

    madre, hija = carga_red(a.tiempo / a.red, d).eval(), Red().to(d)
    opt = torch.optim.Adam(hija.parameters(), lr=5e-4)
    archivo, tramos = Archivo(), {}
    for nombre, carpeta in (("tiempo", a.tiempo), ("pistas", a.pistas)):
        with (carpeta / "ultimo.pkl").open("rb") as f:
            todo = pickle.load(f)
        tramos[nombre] = Logros(1, d)
        tramos[nombre].recupera(todo["logros"])
        # Solo los que traen una pista nueva: la clave es (celda de salida, momento, pistas al acabar)
        if nombre == "pistas":
            tramos[nombre].tramos = {c: t for c, t in tramos[nombre].tramos.items() if c[2] & ~(c[0] >> 16 & 0xFFFF)}
        archivo.hereda(todo["archivo"]["celdas"])
    archivo.prepara()
    print({k: len(t.tramos) for k, t in tramos.items()}, "tramos;", len(archivo.celdas), "celdas", flush=True)

    CABE = 600_000
    M_c, M_e = torch.zeros((CABE, 2, LADO, LADO), dtype=torch.int8, device=d), torch.zeros((CABE, ESTADO), dtype=torch.float16, device=d)
    M_p = torch.zeros((CABE, 9), dtype=torch.float16, device=d)
    lleno = pos = 0
    partidas = Partidas(n)
    V = partidas.v

    def manda(k: int) -> None:
        if rng.random() < a.continuadas:
            _, s, j, _ = archivo.elige(rng)
        else:
            s, j = int(rng.integers(2**31)), np.zeros(0, np.uint8)
        partidas.empieza(k, s, j)

    for k in range(n):
        manda(k)
    t0, paso, errores = time.time(), 0, []
    try:
        while (hecho := (time.time() - t0) / (a.minutos * 60)) < 1:
            for g in opt.param_groups:
                g["lr"] = 5e-4 * (1 - 0.9 * hecho)
            vivo = V["vivo"][:, 0] == JUGANDO
            with torch.no_grad():
                c, e = torch.as_tensor(V["casillas"], device=d), torch.as_tensor(V["estado"], device=d)
                pm = (madre(c, e)[0] / a.temperatura).softmax(1)
                # Al principio juega la madre; poco a poco, la hija.
                suya = torch.rand(n, device=d) < min(1.0, hecho * 2)
                ph = hija(c, e)[0].softmax(1)
                acciones = torch.multinomial(torch.where(suya[:, None], ph, pm), 1)[:, 0].cpu().numpy()
                i = torch.as_tensor(np.flatnonzero(vivo), device=d)
                donde = (pos + torch.arange(len(i), device=d)) % CABE
                M_c[donde], M_e[donde], M_p[donde] = c[i], e[i].half(), pm[i].half()
                pos, lleno = (pos + len(i)) % CABE, min(CABE, lleno + len(i))
            partidas.paso(acciones)
            for k in np.flatnonzero(vivo & (V["fin"][:, 0] == 1)):
                manda(k)
            paso += 1
            if paso % 4 or lleno < 20_000:
                continue
            j = torch.randint(lleno, (1536,), device=d)
            l, _ = hija(M_c[j], M_e[j].float())
            perdida = -(M_p[j].float() * F.log_softmax(l, 1)).sum(1).mean()
            errores.append(perdida.item())
            for nombre, peso in (("tiempo", 0.3), ("pistas", a.peso_pistas)):
                if tramos[nombre].tramos:
                    o_c, o_e, o_a, _ = tramos[nombre].lote(512)
                    perdida = perdida + peso * F.cross_entropy(hija(o_c, o_e)[0], o_a)
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(hija.parameters(), 1.0)
            opt.step()
            if len(errores) % 1000 == 0:
                print(f"{hecho:4.0%}  copia {np.mean(errores[-500:]):.3f}  ejemplos {lleno}", flush=True)
    finally:
        partidas.cierra()
    torch.save(hija.state_dict(), salida / "red.pt")
    print("Terminado", salida / "red.pt")


if __name__ == "__main__":
    main()
