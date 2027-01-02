"""Aprende a jugar desde cero con un solo motivo: pasar de momento del día, encontrar pistas o las dos cosas.

    uv run ejemplos/desde_cero.py --nombre g1-tiempo --motivo tiempo --minutos 60
    uv run ejemplos/desde_cero.py --nombre g1-pistas --motivo pistas --minutos 60

No usa mapa, rutas, guía, reloj ni redes anteriores. Parte de las partidas continúa una que ya había jugado la
propia red, repitiendo sus jugadas desde el principio: así practica sitios a los que le cuesta llegar.
Se para con Ctrl+C y continúa con --seguir.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import multiprocessing as mp
import os
import pickle
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PASOS = 20_000
LADO, ESTADO, ACCIONES = 15, 169, 9
# Lo que cada partida cuenta en cada paso. `zona` y `celda` solo si son nuevas en la partida; si no, -1.
CAMPOS = ("fase", "bonus", "obsequium", "x", "y", "altura", "zona", "celda", "completado", "frase")
IFASE, IBONUS, IOBS, IX, IY, IALT, IZONA, ICELDA, ICOMP, IFRASE = range(len(CAMPOS))
LISTA, JUGANDO = 0, 1  # una partida que no juega está repitiendo jugadas para llegar a su punto de salida
CIERRA = -1


def codigo(fase: int, frase: int, bonus: int, planta: int, x: int, y: int) -> int:
    """La última frase oída también cuenta: dice por dónde va la historia dentro del momento."""
    return fase << 38 | frase << 32 | bonus << 16 | planta << 12 | x << 6 | y


def fase_de(celda: int) -> int:
    return celda >> 38


# ---------------------------------------------------------------- partidas


def _juega(k, reservas, orden, adelante, listo, tubo, errores) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    principal = mp.parent_process()
    try:
        from abadia_rl import ObservadorVisible, _motor
        from abadia_rl.entorno import AbadiaEnv

        env = AbadiaEnv(observador=ObservadorVisible(LADO))
        v = {c: np.frombuffer(m, t).reshape(f)[k] for c, (m, f, t) in reservas.items()}
        prefijo, hecho, pasos, zonas, celdas = None, 0, 0, set(), set()

        def mira(e) -> None:
            fase = 7 * (e["dia"] - 1) + e["momento"]
            x, y, h = env._personajes[0, 1:4].tolist()
            bonus, planta = e["bonus"] & 0xFFFF, h // 11
            frase = e["ultima_frase"]
            zona, celda = codigo(fase, frase, 0, planta, x >> 2, y >> 2), codigo(fase, frase, bonus, planta, x >> 3, y >> 3)
            nz, nc = zona not in zonas, celda not in celdas
            zonas.add(zona), celdas.add(celda)
            v["datos"][:] = fase, bonus, e["obsequium"], x, y, h, zona if nz else -1, celda if nc else -1, e["completado"], frase

        while True:
            while not adelante.acquire(timeout=5):
                if not principal.is_alive():
                    return
            if orden.value == CIERRA:
                return
            if v["vivo"][0] == LISTA:
                if prefijo is None:
                    semilla, prefijo = tubo.recv()
                    env.reset(seed=semilla)
                    hecho = 0
                else:
                    fin = time.perf_counter() + 0.002
                    while hecho < len(prefijo) and time.perf_counter() < fin:
                        _motor.paso(int(prefijo[hecho]), 2)
                        env._lee()
                        hecho += 1
                if hecho == len(prefijo):
                    obs = env.observador.observa(env._estado, env._personajes)
                    v["casillas"][:], v["estado"][:] = obs["casillas"], obs["estado"]
                    pasos, prefijo, zonas, celdas = hecho, None, set(), set()
                    mira(env._estado)
                    v["fin"][0], v["vivo"][0] = 0, JUGANDO
            else:
                obs, _, terminada, _, _ = env.step(int(v["accion"][0]))
                pasos += 1
                e = env._estado
                echado = e["expulsado"] and not e["completado"]
                if not echado:
                    mira(e)
                else:
                    v["datos"][IZONA] = v["datos"][ICELDA] = -1
                v["casillas"][:], v["estado"][:] = obs["casillas"], obs["estado"]
                if terminada or echado or pasos >= MAX_PASOS:
                    v["fin"][0], v["vivo"][0] = 1, LISTA
            listo.release()
    except BaseException:
        errores.put((k, traceback.format_exc()))
        listo.release()


class Partidas:
    """Una por proceso. Tras acabar, cada una espera a que le digan desde dónde seguir con `empieza`."""

    def __init__(self, n: int) -> None:
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["__main__", "abadia_rl.entorno"])  # así comparten las bibliotecas: sin esto, 300 MB cada una
        formas = {
            "casillas": ((n, 2, LADO, LADO), np.int8), "estado": ((n, ESTADO), np.float32), "accion": ((n, 1), np.int64),
            "fin": ((n, 1), np.int8), "vivo": ((n, 1), np.int8), "datos": ((n, len(CAMPOS)), np.int64),
        }
        reservas = {c: (ctx.RawArray("b", int(np.prod(f)) * np.dtype(t).itemsize), f, np.dtype(t).str) for c, (f, t) in formas.items()}
        self.v = {c: np.frombuffer(m, t).reshape(f) for c, (m, f, t) in reservas.items()}
        self.n, self.orden = n, ctx.RawValue("i", 0)
        self.adelante, self.listo, self.errores = [ctx.Semaphore(0) for _ in range(n)], ctx.Semaphore(0), ctx.SimpleQueue()
        self.tubos, self.procesos = [], []
        for k in range(n):
            mio, suyo = ctx.Pipe()
            p = ctx.Process(target=_juega, daemon=True, args=(k, reservas, self.orden, self.adelante[k], self.listo, suyo, self.errores))
            p.start()
            self.tubos.append(mio), self.procesos.append(p)

    def empieza(self, k: int, semilla: int, jugadas: np.ndarray) -> None:
        self.tubos[k].send((semilla, jugadas))

    def paso(self, acciones: np.ndarray, activas: list[int] | None = None) -> None:
        """Con `activas`, las demás se quedan paradas."""
        activas = range(self.n) if activas is None else activas
        self.v["accion"][:, 0] = acciones
        for k in activas:
            self.adelante[k].release()
        for _ in activas:
            while not self.listo.acquire(timeout=20):
                muertas = [k for k, p in enumerate(self.procesos) if not p.is_alive()]
                if muertas and self.errores.empty():
                    raise RuntimeError(f"Se han cerrado de golpe las partidas {muertas}")
        if not self.errores.empty():
            raise RuntimeError("Ha fallado la partida %d:\n%s" % self.errores.get())

    def cierra(self) -> None:
        self.orden.value = CIERRA
        for s in self.adelante:
            s.release()
        for p in self.procesos:
            p.join(5)
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------- red


class Red(nn.Module):
    """Ve lo mismo que un jugador (ObservadorVisible). Distingue la casilla exacta en la que está."""

    def __init__(self, ancho: int = 512) -> None:
        super().__init__()
        self.ancho = ancho
        self.ojos = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Flatten(),
        )
        self.ex, self.ey = nn.Embedding(256, 32), nn.Embedding(256, 32)
        self.eh, self.em = nn.Embedding(64, 16), nn.Embedding(64, 32)
        self.register_buffer("ondas", 2.0 ** torch.arange(6) * math.pi)
        self.junta = nn.Sequential(nn.Linear(32 * 64 + ESTADO + 112 + 24, ancho), nn.LayerNorm(ancho), nn.ReLU())
        self.pi = nn.Sequential(nn.Linear(ancho, 256), nn.ReLU(), nn.Linear(256, ACCIONES))
        self.vf = nn.Sequential(nn.Linear(ancho, 256), nn.ReLU(), nn.Linear(256, 1))
        nn.init.orthogonal_(self.pi[-1].weight, 0.01), nn.init.zeros_(self.pi[-1].bias)

    def tronco(self, casillas: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        s, q = casillas[:, 0], casillas[:, 1]
        plano = torch.stack([s == -1, s == 0, s == 1, s == 2, q == 1, q == 2], 1).float()
        x, y, h = (e[:, :3] * 255).round().long().unbind(1)
        momento = (e[:, 23] * 7).round().long() * 7 + e[:, 24:31].argmax(1)
        f = (e[:, :2, None] * self.ondas).flatten(1)
        return self.junta(torch.cat([
            self.ojos(plano), e, self.ex(x), self.ey(y), self.eh(h.clamp(0, 63)), self.em(momento), f.sin(), f.cos(),
        ], 1))

    def forward(self, casillas: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tronco(casillas, e)
        return self.pi(t), self.vf(t).squeeze(1)


class Pareja(nn.Module):
    """Una red juega y otra, aparte, valora. Así, aprender a valorar no estropea cómo juega."""

    def __init__(self, actor: Red, critico: Red) -> None:
        super().__init__()
        self.actor, self.critico = actor, critico

    def forward(self, casillas: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(casillas, e)[0], self.critico(casillas, e)[1]


def quien_juega(red: Red | Pareja) -> Red:
    return red.actor if isinstance(red, Pareja) else red


def carga_red(ruta: str | Path, dispositivo: str = "cpu") -> Red:
    d = torch.load(ruta, map_location=dispositivo, weights_only=True)
    red = Red(d["junta.0.weight"].shape[0]).to(dispositivo)
    red.load_state_dict(d)
    return red


# ---------------------------------------------------------------- memoria propia


class Archivo:
    """Cómo llegó la propia red a cada sitio en cada momento: la semilla y las jugadas desde el principio.

    De cada celda (momento, última frase, pistas, zona de 8x8) queda la partida con más obsequium y que antes llegó desde que empezó el momento (50 pasos
    valen un punto): los momentos duran poco, y quien sale tarde ya no llega.
    Es la idea de Go-Explore (Ecoffet et al., 2021), pero quien explora es la red.
    """

    def __init__(self) -> None:
        self.celdas: dict[int, tuple[int, int, np.ndarray, int]] = {}  # obsequium, semilla, jugadas, pasos del momento
        self.visitas: collections.Counter = collections.Counter()
        self.logros: dict[int, tuple[float, float]] = {}  # por momento: premios logrados saliendo de él, e intentos

    def mete(self, celda: int, obsequium: int, semilla: int, jugadas: np.ndarray, edad: int = 9999) -> None:
        self.visitas[celda] += 1
        otra = self.celdas.get(celda)
        if otra is None or obsequium - edad / 50 > otra[0] - otra[3] / 50:
            self.celdas[celda] = obsequium, semilla, jugadas.copy(), edad

    def hereda(self, celdas: dict) -> None:
        for c, x in celdas.items():
            self.visitas[c] -= 1  # no ha estado ella
            self.mete(c, *x)

    def apunta(self, fase: int, logrado: bool) -> None:
        a, n = self.logros.get(fase, (0.0, 0.0))
        self.logros[fase] = a * 0.98 + logrado, n * 0.98 + 1

    def prepara(self) -> None:
        """Primero el momento: tres de cada diez veces el más lejano, y si no, más los que a veces salen y a veces no.
        En él, a partes iguales entre las últimas frases oídas, y de cada una las celdas menos visitadas."""
        self.por_fase = collections.defaultdict(list)
        for c in self.celdas:
            self.por_fase[fase_de(c)].append(c)
        self.fases = sorted(self.por_fase)
        p = np.array([(a + 0.5) / (n + 1) for a, n in (self.logros.get(f, (0.0, 0.0)) for f in self.fases)])
        self.pf = p * (1 - p) + 0.03
        self.pf *= 0.7 / self.pf.sum()
        self.pf[-1] += 0.3
        self.pc = {}
        for f, cs in self.por_fase.items():
            w = np.array([1 / math.sqrt(self.visitas[c] + 1) for c in cs])
            _, de = np.unique([c >> 32 for c in cs], return_inverse=True)
            self.pc[f] = w / np.bincount(de, w)[de] / (de.max() + 1)

    def elige(self, rng: np.random.Generator) -> tuple[int, int, np.ndarray, int]:
        f = self.fases[rng.choice(len(self.fases), p=self.pf)]
        c = self.por_fase[f][rng.choice(len(self.pc[f]), p=self.pc[f])]
        return c, *self.celdas[c][1:]


class Caminos:
    """Sus propias partidas que llegaron a un premio, para practicarlas de atrás adelante (Salimans y Chen, 2018).

    De cada premio (pasar a un momento, encontrar una pista) guarda su mejor partida. Practica saliendo de poco antes
    del premio y, cuando le sale a menudo, de un poco más atrás, hasta llegar al principio de la partida.
    """

    def __init__(self) -> None:
        self.todos: dict[str, tuple[float, int, np.ndarray]] = {}  # premio: nota, semilla, jugadas
        self.atras: dict[str, float] = {}  # de cuántos pasos antes sale
        self.sale: dict[str, tuple[float, int]] = {}  # cada cuánto le sale desde ahí, y en cuántos intentos

    def mete(self, premio: str, nota: float, semilla: int, jugadas: np.ndarray, renueva: bool = False) -> None:
        """`renueva`: la guarda aunque no sea la mejor, para practicar cómo llega de verdad y no un golpe de suerte."""
        if premio not in self.todos or nota > self.todos[premio][0] or renueva:
            self.todos[premio] = nota, semilla, jugadas.copy()
            self.atras.setdefault(premio, 20.0)
            self.sale.setdefault(premio, (0.0, 0))

    def apunta(self, premio: str, logrado: bool) -> None:
        s, n = self.sale[premio]
        s, n = s + (logrado - s) * max(0.06, 1 / (n + 1)), n + 1
        if n >= 16 and s > 0.35 and self.atras[premio] < len(self.todos[premio][2]):
            self.atras[premio], n = self.atras[premio] * (1.5 if s > 0.8 else 1.15) + 5, 8
        elif n >= 30 and s < 0.06:
            self.atras[premio], n = max(20.0, self.atras[premio] * 0.6), 8
        self.sale[premio] = s, n

    def elige(self, rng: np.random.Generator) -> tuple[str, int, np.ndarray]:
        # Más los primeros que aún no domina: si falla en ellos, al resto no llega jugando desde el principio.
        premios = sorted(self.todos, key=lambda c: len(self.todos[c][2]))
        domina = np.array([self.atras[c] >= len(self.todos[c][2]) and self.sale[c][0] > 0.6 for c in premios])
        w = np.where(domina, 0.1, 1 / np.maximum(1, np.cumsum(~domina)) ** 1.5)
        c = premios[rng.choice(len(premios), p=w / w.sum())]
        _, semilla, jugadas = self.todos[c]
        return c, semilla, jugadas[: max(0, len(jugadas) - int(self.atras[c] * rng.uniform(0.7, 1)) - 1)]


class Logros:
    """Los tramos propios que acabaron en premio, para repetirlos (self-imitation learning, Oh et al., 2018).

    De cada sitio de salida y premio queda el tramo más corto. Viven en la GPU, en un búfer circular.
    """

    def __init__(self, cabe: int, dispositivo: str) -> None:
        self.cabe, self.fin, self.d = cabe, 0, dispositivo
        self.casillas = torch.zeros((cabe, 2, LADO, LADO), dtype=torch.int8, device=dispositivo)
        self.estado = torch.zeros((cabe, ESTADO), dtype=torch.float16, device=dispositivo)
        self.accion = torch.zeros(cabe, dtype=torch.int64, device=dispositivo)
        self.retorno = torch.zeros(cabe, device=dispositivo)
        self.tramos: dict[tuple, tuple[int, int]] = {}  # clave: (inicio, pasos)

    def mete(self, clave: tuple, casillas, estado, accion, retorno) -> None:
        n = len(accion)
        if n > self.cabe or (clave in self.tramos and self.tramos[clave][1] <= n):
            return
        if self.fin + n > self.cabe:
            self.fin = 0
        i, j = self.fin, self.fin + n
        self.tramos = {c: (a, m) for c, (a, m) in self.tramos.items() if c != clave and (a + m <= i or a >= j)}
        self.casillas[i:j], self.estado[i:j] = torch.as_tensor(casillas, device=self.d), torch.as_tensor(estado, device=self.d)
        self.accion[i:j], self.retorno[i:j] = torch.as_tensor(accion, device=self.d).long(), torch.as_tensor(retorno, device=self.d)
        self.tramos[clave], self.fin = (i, n), j

    def lote(self, n: int):
        t = torch.tensor(list(self.tramos.values()), device=self.d)
        q = t[torch.randint(len(t), (n,), device=self.d)]
        i = q[:, 0] + (torch.rand(n, device=self.d) * q[:, 1]).long()
        return self.casillas[i], self.estado[i].float(), self.accion[i], self.retorno[i]

    def guarda(self) -> dict:
        return {k: (x.cpu() if torch.is_tensor(x := getattr(self, k)) else x) for k in ("casillas", "estado", "accion", "retorno", "tramos", "fin")}

    def recupera(self, d: dict) -> None:
        for k, x in d.items():
            setattr(self, k, x.to(self.d) if torch.is_tensor(x) else x)


# ---------------------------------------------------------------- entrenamiento


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nombre", required=True)
    p.add_argument("--motivo", choices=("tiempo", "pistas", "juego"), required=True,
                   help="tiempo: 1 por momento del día. pistas: 4 por pista. juego: 1 y 4, como puntúa el propio juego")
    p.add_argument("--minutos", type=float, default=60)
    p.add_argument("--partidas", type=int, default=80)
    p.add_argument("--tanda", type=int, default=128, help="pasos de cada partida entre aprendizajes")
    p.add_argument("--curiosidad", type=float, help="premio por llegar a sitios poco vistos en cada momento y tras cada frase. Por defecto, 0.3 con --motivo pistas y 0.15 con los demás")
    p.add_argument("--obsequium", type=float, help="premio por punto de obsequium ganado o perdido. Por defecto, 0 con --motivo pistas y 0.02 con los demás")
    p.add_argument("--continuadas", type=float, default=0.6, help="qué parte de las partidas continúa una propia")
    p.add_argument("--aburre", type=int, help="pasos sin pisar nada raro tras los que una partida continuada se deja y se prueba en otro sitio. Por defecto, 250 con --motivo pistas y nunca con los demás")
    p.add_argument("--fallos", type=float, default=0.2, help="qué parte de las partidas retoma, un rato antes de perder, una de las últimas jugadas desde el principio")
    p.add_argument("--caminos", type=float, default=0.4, help="qué parte de las partidas practica, de atrás adelante, las propias que llegaron a un premio")
    p.add_argument("--entropia", type=float, default=0.01)
    p.add_argument("--ritmo", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.998)
    p.add_argument("--imita", type=int, default=6, help="lotes de tramos propios buenos en cada aprendizaje")
    p.add_argument("--desde", type=Path, help="red.pt de la que parte. Sin esto, empieza sin saber nada")
    p.add_argument("--critico", type=Path, help="red.pt con la que empieza a valorar. Con esto, jugar y valorar son dos redes")
    p.add_argument("--archivos", type=Path, nargs="*", default=[], help="ultimo.pkl de sus madres: hereda a dónde habían llegado")
    p.add_argument("--ancla", type=float, default=0.0, help="con --desde, cuánto cuesta alejarse de cómo jugaba esa red. Baja hasta cero en --suelta minutos")
    p.add_argument("--ancla-mejor", type=float, default=0.1, help="cuánto cuesta alejarse de la mejor versión de sí misma, medida por dónde acaban sus partidas desde el principio")
    p.add_argument("--suelta", type=float, default=40)
    p.add_argument("--calienta", type=int, default=0, help="tandas en las que solo aprende a valorar, para no estropear lo que ya sabe la de --desde")
    p.add_argument("--comparte", type=Path, nargs="*", default=[], help="carpetas de otras redes en marcha: cada 10 minutos hereda a dónde han llegado, pero no lo que saben")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--dispositivo", default="cuda")
    p.add_argument("--carpeta", type=Path, default=Path("modelos/desde-cero"))
    p.add_argument("--seguir", action="store_true")
    a = p.parse_args()

    carpeta, d, n, T = a.carpeta / a.nombre, a.dispositivo, a.partidas, a.tanda
    ultimo = carpeta / "ultimo.pkl"
    if ultimo.exists() != a.seguir:
        raise SystemExit(f"{'Ya hay' if ultimo.exists() else 'No hay'} un entrenamiento en {carpeta}: revisa --seguir y --nombre")
    carpeta.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(a.semilla)
    rng = np.random.default_rng(a.semilla)
    cuanta = a.curiosidad if a.curiosidad is not None else (0.3 if a.motivo == "pistas" else 0.15)
    aburre = a.aburre if a.aburre is not None else (250 if a.motivo == "pistas" else 0)
    por_obsequium = a.obsequium if a.obsequium is not None else (0.0 if a.motivo == "pistas" else 0.02)
    por_fase, por_pista = {"tiempo": (1, 0), "pistas": (0, 4), "juego": (1, 4)}[a.motivo]

    red = (carga_red(a.desde, d) if a.desde else Red().to(d))
    if a.seguir:
        with ultimo.open("rb") as f:
            todo = pickle.load(f)
    if a.critico or a.seguir and "actor.ex.weight" in todo["red"]:
        red = Pareja(red, carga_red(a.critico, d) if a.critico else Red().to(d))
    madre = carga_red(a.desde, d).eval() if a.desde and a.ancla else None
    media = copy.deepcopy(red).eval()  # la media de los últimos minutos baila menos que la red de un momento dado
    mejor, nota_mejor, medidas = None, -1.0, 0
    fallos = collections.deque(maxlen=150)
    opt = torch.optim.Adam(red.parameters(), lr=a.ritmo, eps=1e-5)
    caminos = Caminos()
    archivo, logros, conteos, total = Archivo(), Logros(400_000, d), collections.Counter(), 0
    if a.seguir:
        for g in todo["opt"]["param_groups"]:
            g["lr"] = a.ritmo
        red.load_state_dict(todo["red"]), media.load_state_dict(todo.get("media", todo["red"])), opt.load_state_dict(todo["opt"]), logros.recupera(todo["logros"])
        archivo.__dict__.update(todo["archivo"])
        archivo.celdas = {c: x if len(x) == 4 else (*x, 9999) for c, x in archivo.celdas.items()}
        conteos, total = todo["conteos"], todo["total"]
        caminos.__dict__.update(todo.get("caminos", {}))
        if todo.get("mejor"):
            mejor, nota_mejor = copy.deepcopy(red), todo["nota_mejor"]
            mejor.load_state_dict(todo["mejor"])
    for ruta in a.archivos:
        with ruta.open("rb") as f:
            heredado = pickle.load(f)
        archivo.hereda(heredado["archivo"]["celdas"])
        conteos.update(heredado["conteos"])  # lo que ellas ya vieron no es nuevo
        suyos = heredado.get("caminos", {"todos": {}})
        for premio, camino_ in suyos["todos"].items():
            if por_fase and premio.startswith("momento") or por_pista and premio.startswith("pista"):
                caminos.mete(premio, *camino_)
                caminos.atras[premio] = max(caminos.atras[premio], suyos["atras"][premio] / 2)
        q = heredado["logros"]
        for clave, (i, m) in q["tramos"].items():
            pasa, encuentra = clave[1] > fase_de(clave[0]), clave[2] & ~(clave[0] >> 16 & 0xFFFF)
            if por_fase and pasa or por_pista and encuentra:
                logros.mete(clave, q["casillas"][i : i + m], q["estado"][i : i + m], q["accion"][i : i + m], q["retorno"][i : i + m])

    def guarda() -> None:
        torch.save(quien_juega(red).state_dict(), carpeta / "red.pt"), torch.save(quien_juega(media).state_dict(), carpeta / "media.pt")
        if mejor:
            torch.save(quien_juega(mejor).state_dict(), carpeta / "mejor.pt")
        todo = dict(mejor=mejor.state_dict() if mejor else None, nota_mejor=nota_mejor, red=red.state_dict(), media=media.state_dict(), opt=opt.state_dict(), logros=logros.guarda(), conteos=conteos, total=total, caminos=vars(caminos),
                    archivo={k: getattr(archivo, k) for k in ("celdas", "visitas", "logros")})
        with (carpeta / "ultimo.tmp").open("wb") as f:
            pickle.dump(todo, f, protocol=5)
        (carpeta / "ultimo.tmp").replace(ultimo)
        with (carpeta / "celdas.tmp").open("wb") as f:
            pickle.dump((archivo.celdas, caminos.todos), f, protocol=5)
        (carpeta / "celdas.tmp").replace(carpeta / "celdas.pkl")
        for otra in a.comparte:
            if (suyas := otra / "celdas.pkl").exists():
                sus_celdas, sus_caminos = pickle.loads(suyas.read_bytes())
                archivo.hereda(sus_celdas)
                for premio, camino_ in sus_caminos.items():
                    if por_pista and premio.startswith("pista"):
                        caminos.mete(premio, *camino_)
                archivo.prepara()

    # Lo jugado en esta tanda, y por partida lo que hace falta para archivarla y repetir sus tramos.
    B_c, B_e = torch.zeros((T, n, 2, LADO, LADO), dtype=torch.int8, device=d), torch.zeros((T, n, ESTADO), device=d)
    B_a, B_lp, B_v, B_r, B_fin, B_ok = (torch.zeros((T, n), device=d) for _ in range(6))
    jugadas = np.zeros((n, MAX_PASOS + 1), np.uint8)
    camino: list[str | None] = [None] * n
    semilla, pasos, salida, desde0 = [0] * n, np.zeros(n, int), [0] * n, np.ones(n, bool)
    TRAMO = 2000  # lo más largo que se guarda para repetir
    H_c, H_e = np.zeros((n, TRAMO, 2, LADO, LADO), np.int8), np.zeros((n, TRAMO, ESTADO), np.float16)
    H_r, tramo, clave0 = np.zeros((n, TRAMO), np.float32), np.zeros(n, int), [0] * n
    logrado = [False] * n
    previo = np.zeros((n, len(CAMPOS)), np.int64)
    # edad: pasos que lleva en el momento del día. sosa: pasos sin pisar nada raro
    ciegos, terca, edad, sosa = (np.zeros(n, int) for _ in range(4))
    finales = collections.deque(maxlen=200)  # partidas desde el principio: fase, pistas, obsequium
    lejos, pistas_vistas, seguir, descuadres, continuadas = 0, collections.Counter(), True, 0, 0

    partidas = Partidas(n)
    V = partidas.v

    def manda(k: int) -> None:
        nonlocal continuadas
        camino[k] = None
        if fallos and rng.random() < a.fallos:
            semilla[k], j = fallos[rng.integers(len(fallos))]
            j = j[: max(0, len(j) - int(rng.integers(100, 1600)))]
            salida[k], edad[k], ciegos[k] = -1, 9999 if len(j) else 0, 0
            continuadas += 1
        elif caminos.todos and rng.random() < a.caminos:
            camino[k], semilla[k], j = caminos.elige(rng)
            salida[k], edad[k], ciegos[k] = -1, 9999 if len(j) else 0, 0
            continuadas += 1
        elif archivo.celdas and hasattr(archivo, "fases") and rng.random() < a.continuadas:
            salida[k], semilla[k], j, edad[k] = archivo.elige(rng)
            continuadas += 1
            # La mitad de las que continúan empiezan a ciegas, con jugadas al azar que se repiten: así prueba lo que la
            # red ya no haría, como quedarse quieta. De esos pasos solo aprende si acaban en premio.
            ciegos[k], terca[k] = (rng.integers(10, 80) if rng.random() < 0.5 else 0), rng.integers(ACCIONES)
        else:
            ciegos[k] = edad[k] = 0
            salida[k], semilla[k], j = -1, int(rng.integers(2**31)), np.zeros(0, np.uint8)
        desde0[k], pasos[k] = len(j) == 0, len(j)
        jugadas[k, : len(j)] = j
        partidas.empieza(k, semilla[k], j)

    def para(*_):
        nonlocal seguir
        seguir = False

    signal.signal(signal.SIGINT, para), signal.signal(signal.SIGTERM, para)
    for k in range(n):
        manda(k)
    vivo, relojes = np.zeros(n, bool), collections.Counter()
    t0 = t_reg = t_guarda = time.time()
    total_reg, tandas = total, 0
    acciones = np.zeros(n, np.int64)
    try:
        while seguir and time.time() - t0 < a.minutos * 60:
            red.eval()
            for t in range(T):
                t2 = time.perf_counter()
                with torch.no_grad():
                    c, e = torch.as_tensor(V["casillas"], device=d), torch.as_tensor(V["estado"], device=d)
                    l, val = red(c, e)
                    lp = F.log_softmax(l, 1)
                    ac = torch.multinomial(lp.exp(), 1)
                    B_c[t], B_e[t], B_a[t], B_lp[t], B_v[t] = c, e, ac[:, 0], lp.gather(1, ac)[:, 0], val
                    acciones, valores = ac[:, 0].cpu().numpy(), val.cpu().numpy()
                t1 = time.perf_counter()
                relojes['red'] += t1 - t2
                antes_vivo = vivo.copy()
                a_ciegas = antes_vivo & (ciegos > 0)
                for k in np.flatnonzero(a_ciegas):
                    if rng.random() < 0.15:
                        terca[k] = rng.integers(ACCIONES)
                    acciones[k] = terca[k]
                ciegos[a_ciegas] -= 1
                for k in np.flatnonzero(antes_vivo):
                    if tramo[k] < TRAMO:
                        H_c[k, tramo[k]], H_e[k, tramo[k]] = V["casillas"][k], V["estado"][k]
                    jugadas[k, pasos[k]] = acciones[k]
                t3 = time.perf_counter()
                partidas.paso(acciones)
                t4 = time.perf_counter()
                relojes['juego'] += t4 - t3
                datos, fin = V["datos"], V["fin"][:, 0] == 1
                r, dejada = np.zeros(n, np.float32), np.zeros(n, bool)
                # Pasos de verdad: la partida jugaba antes de este paso.
                j = np.flatnonzero(antes_vivo)
                pasos[j] += 1
                fase, antes = datos[j, IFASE], previo[j]
                sube = np.maximum(fase - antes[:, IFASE], 0)
                edad[j] = np.where(sube > 0, 0, edad[j] + 1)
                nuevas = [int(b & ~q).bit_count() for b, q in zip(datos[j, IBONUS], antes[:, IBONUS])]
                premio = (por_fase * sube + por_pista * np.array(nuevas, dtype=int)).astype(np.float32)
                premio[datos[j, ICOMP] == 1] += 20
                r[j] = premio + por_obsequium * (datos[j, IOBS] - antes[:, IOBS])
                for i, k in enumerate(j):
                    q = tramo[k]
                    if q < TRAMO:
                        H_r[k, q] = premio[i]
                    tramo[k] += 1
                    fila = datos[k]
                    sosa[k] += 1
                    if fila[IZONA] >= 0:
                        conteos[int(fila[IZONA])] += 1
                        if conteos[int(fila[IZONA])] <= 5:
                            sosa[k] = 0
                        if cuanta:
                            r[k] += cuanta / math.sqrt(conteos[int(fila[IZONA])])
                    if fila[ICELDA] >= 0 and not fin[k]:
                        archivo.mete(int(fila[ICELDA]), int(fila[IOBS]), semilla[k], jugadas[k, : pasos[k]], int(edad[k]))
                    if nuevas[i]:
                        for b in range(16):
                            if fila[IBONUS] >> b & 1 and not previo[k, IBONUS] >> b & 1:
                                pistas_vistas[b] += 1
                    hitos = [f"momento {int(fila[IFASE])}"] * bool(por_fase and sube[i])
                    if por_pista and nuevas[i]:
                        hitos += [f"pista {1 << b:#06x}" for b in range(16) if (fila[IBONUS] & ~previo[k, IBONUS]) >> b & 1]
                    for hito in hitos:
                        caminos.mete(hito, float(fila[IOBS]) - pasos[k] / 200, semilla[k], jugadas[k, : pasos[k]], desde0[k] and rng.random() < 0.05)
                        if hito == camino[k]:
                            caminos.apunta(hito, True)
                            camino[k] = None
                    if premio[i] > 0:
                        logrado[k] = True
                        m = tramo[k]
                        if m <= TRAMO:
                            g = premio[i] * a.gamma ** np.arange(m - 1, -1, -1, dtype=np.float32)
                            clave = clave0[k], int(fila[IFASE]), int(fila[IBONUS])
                            logros.mete(clave, H_c[k, :m], H_e[k, :m], jugadas[k, pasos[k] - m : pasos[k]], g)
                        tramo[k] = 0
                        clave0[k] = codigo(*map(int, (fila[IFASE], fila[IFRASE], fila[IBONUS], fila[IALT] // 11, fila[IX] >> 3, fila[IY] >> 3)))
                    if fin[k]:
                        if desde0[k]:
                            medidas += 1
                            if not fila[ICOMP]:
                                fallos.append((semilla[k], jugadas[k, : pasos[k]].copy()))
                            finales.append((int(fila[IFASE]), int(fila[IBONUS]).bit_count(), int(previo[k, IOBS]), int(fila[ICOMP])))
                        if fila[ICOMP]:
                            (carpeta / "ganadas").mkdir(exist_ok=True)
                            np.save(carpeta / "ganadas" / f"{total}-{k}.npy", dict(semilla=semilla[k], jugadas=jugadas[k, : pasos[k]].copy()), allow_pickle=True)
                        if camino[k]:
                            caminos.apunta(camino[k], False)
                        if salida[k] >= 0:
                            archivo.apunta(fase_de(salida[k]), logrado[k])
                        manda(k)
                    elif aburre and salida[k] >= 0 and sosa[k] > aburre and not premio[i]:
                        r[k] += a.gamma * float(valores[k])  # no ha perdido: lo que venía después vale lo que la red esperaba
                        dejada[k] = True
                        V["vivo"][k, 0] = LISTA
                        archivo.apunta(fase_de(salida[k]), logrado[k])
                        manda(k)
                lejos = max(lejos, int(fase.max(initial=0)))
                previo[:] = datos
                vivo = V["vivo"][:, 0] == JUGANDO
                for k in np.flatnonzero(vivo & ~antes_vivo):  # acaba de llegar a su punto de salida
                    fila = datos[k]
                    tramo[k], sosa[k], logrado[k] = 0, 0, False
                    clave0[k] = codigo(*map(int, (fila[IFASE], fila[IFRASE], fila[IBONUS], fila[IALT] // 11, fila[IX] >> 3, fila[IY] >> 3)))
                    if salida[k] >= 0 and clave0[k] != salida[k]:
                        descuadres += 1
                B_r[t] = torch.as_tensor(r, device=d)
                B_fin[t] = torch.as_tensor((fin | dejada) & antes_vivo, device=d).float()
                B_ok[t] = torch.as_tensor(antes_vivo & ~a_ciegas, device=d).float()
                relojes['cuentas'] += time.perf_counter() - t4 + t3 - t1
            total += int(B_ok.sum())
            t2 = time.perf_counter()

            with torch.no_grad():
                _, sig = red(torch.as_tensor(V["casillas"], device=d), torch.as_tensor(V["estado"], device=d))
                ventaja, g = torch.zeros_like(B_r), torch.zeros(n, device=d)
                for t in range(T - 1, -1, -1):
                    sigue = 1 - B_fin[t]
                    delta = B_r[t] + a.gamma * sig * sigue - B_v[t]
                    g = delta + a.gamma * 0.95 * sigue * g
                    ventaja[t] = g
                    sig = B_v[t]
                    # Los pasos de espera no son de nadie: lo que hay antes ya acabó.
                    g = g * B_ok[t]
                meta = ventaja + B_v
            red.train()
            validos = torch.nonzero(B_ok.flatten()).squeeze(1)
            x_c, x_e, x_a, x_lp, x_g, x_m = (x.flatten(0, 1) for x in (B_c, B_e, B_a.long(), B_lp, ventaja, meta))
            ancla = a.ancla * max(0.0, 1 - (time.time() - t0) / (a.suelta * 60)) if madre else 0.0
            entropias, calienta = [], a.calienta > tandas
            tandas += 1
            for _ in range(4):
                for i in validos[torch.randperm(len(validos), device=d)].split(2560):
                    if len(i) < 512:
                        continue
                    l, val = red(x_c[i], x_e[i])
                    lp = F.log_softmax(l, 1)
                    g = x_g[i]
                    g = (g - g.mean()) / g.std().clamp(min=0.01)  # sin premios a la vista, no se agranda el ruido
                    razon = (lp.gather(1, x_a[i, None])[:, 0] - x_lp[i]).exp()
                    ent = -(lp.exp() * lp).sum(1).mean()
                    perdida = -torch.min(razon * g, razon.clamp(0.8, 1.2) * g).mean() + 0.5 * F.smooth_l1_loss(val, x_m[i]) - a.entropia * ent
                    if ancla:
                        with torch.no_grad():
                            suya = F.log_softmax(madre(x_c[i], x_e[i])[0], 1)
                        perdida = perdida + ancla * F.kl_div(lp, suya, log_target=True, reduction="batchmean")
                    if mejor and a.ancla_mejor:
                        with torch.no_grad():
                            suya = F.log_softmax(mejor(x_c[i], x_e[i])[0], 1)
                        perdida = perdida + a.ancla_mejor * F.kl_div(lp, suya, log_target=True, reduction="batchmean")
                    if calienta:
                        perdida = F.smooth_l1_loss(val if isinstance(red, Pareja) else red.vf(red.tronco(x_c[i], x_e[i]).detach()).squeeze(1), x_m[i])
                    opt.zero_grad(set_to_none=True)
                    perdida.backward()
                    nn.utils.clip_grad_norm_(red.parameters(), 0.5)
                    opt.step()
                entropias.append(ent.item())
            if logros.tramos and not calienta:
                for _ in range(a.imita):
                    o_c, o_e, o_a, o_g = logros.lote(1024)
                    l, val = red(o_c, o_e)
                    mejora = (o_g - val).clamp(0, 1).detach()
                    perdida = -(F.log_softmax(l, 1).gather(1, o_a[:, None])[:, 0] * mejora).mean()
                    opt.zero_grad(set_to_none=True)
                    perdida.backward()
                    nn.utils.clip_grad_norm_(red.parameters(), 0.5)
                    opt.step()
            with torch.no_grad():
                for m, x in zip(media.parameters(), red.parameters()):
                    m.lerp_(x, 0.003)
            if medidas >= finales.maxlen and por_fase:
                # Nota de las últimas 200 partidas desde el principio. Si supera a la mejor, ocupa su sitio; si se ha
                # estropeado mucho, vuelve a ella.
                nota = float(np.mean([f + 4 * p * bool(por_pista) for f, p, *_ in finales]))
                if nota > nota_mejor + 0.2:
                    mejor, nota_mejor, medidas = copy.deepcopy(red).eval(), nota, 0
                    print(f"Nueva mejor: {nota:.2f}", flush=True)
                elif nota < nota_mejor - 3:
                    # Recupera cómo jugaba, pero no cómo valoraba, que con los días mejora. Antes de tocar nada, lo reajusta.
                    quien_juega(red).load_state_dict(quien_juega(mejor).state_dict())
                    opt.state.clear()
                    a.calienta = tandas + 20
                    medidas = 0
                    print(f"Vuelve a la mejor ({nota_mejor:.2f}): estaba en {nota:.2f}", flush=True)
            archivo.prepara()
            relojes['aprender'] += time.perf_counter() - t2

            if (ahora := time.time()) - t_reg > 60:
                F_ = np.array(finales) if finales else np.zeros((1, 4))
                linea = dict(
                    pasos=total, ritmo=round((total - total_reg) / (ahora - t_reg)), fase=round(float(F_[:, 0].mean()), 2), fase_max=int(F_[:, 0].max()),
                    pistas=round(float(F_[:, 1].mean()), 2), ganadas=int(F_[:, 3].sum()), lejos=lejos, celdas=len(archivo.celdas), tramos=len(logros.tramos),
                    entropia=round(float(np.mean(entropias)), 2), vistas={hex(1 << b): c for b, c in sorted(pistas_vistas.items())},
                    descuadres=f"{descuadres}/{continuadas}", validos=round(len(validos) / (T * n), 2), min=round((ahora - t0) / 60),
                    caminos={c: f"{x:.0f}/{len(caminos.todos[c][2])} {caminos.sale[c][0]:.0%}" for c, x in caminos.atras.items()},
                    tiempos={c: round(x / (ahora - t_reg), 2) for c, x in relojes.items()},
                )
                print(json.dumps(linea), flush=True)
                with (carpeta / "registro.jsonl").open("a") as f:
                    f.write(json.dumps(linea) + "\n")
                t_reg, total_reg = ahora, total
                pistas_vistas.clear(), relojes.clear()
            if time.time() - t_guarda > 600:
                guarda()
                t_guarda = time.time()
        guarda()
        print("Terminado", flush=True)
    finally:
        partidas.cierra()


if __name__ == "__main__":
    main()
