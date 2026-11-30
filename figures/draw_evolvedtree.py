"""Architecture figure of the hybrid model (EvolveDTree), drawn with matplotlib.

Usage:
    python figures/draw_evolvedtree.py      # writes figures/evolvedtree_architecture.png and .svg
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.dirname(os.path.abspath(__file__))

C_DATA = "#e8eef7"      # data / preprocessing
C_KMEANS = "#e3f2e1"    # unsupervised
C_GA = "#fdf0dc"        # evolutionary
C_TREE = "#f6e1e1"      # supervised
C_EDGE = "#3a3a3a"
C_GA_EDGE = "#c98a1d"
C_GREEN = "#4c9a3f"

fig, ax = plt.subplots(figsize=(16, 10.5))
ax.set_xlim(0, 160)
ax.set_ylim(-6, 100)
ax.axis("off")


def box(x, y, w, h, title, body="", color="#ffffff", edge=C_EDGE, title_size=11.5, body_size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc=color, ec=edge, lw=1.5))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color="#1f1f1f")
    ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=body_size,
            color="#333333", linespacing=1.4)


def arrow(x0, y0, x1, y1, color=C_EDGE, lw=1.7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0))


def polyline_arrow(points, color, lw=1.7):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="round")
    arrow(xs[-2], ys[-2], xs[-1], ys[-1], color, lw)


# ------------------------------------------------------------------ title
ax.text(80, 97.5, "Arquitetura do modelo híbrido EvolveDTree", ha="center", va="center",
        fontsize=18, fontweight="bold")
ax.text(80, 93.3, "K-means (não supervisionado)  +  algoritmo genético (evolutivo)  +  "
        "árvore de decisão (supervisionado)", ha="center", va="center", fontsize=11.5, color="#444444")

# ------------------------------------------------------------------ row 1: data flow
y1, h1, w1 = 72, 16, 34
xs1 = [3, 43, 83, 123]
box(xs1[0], y1, w1, h1, "1. Treino do fold externo",
    "alunos da partição de treino\nda validação cruzada\nestratificada (10 partições)", C_DATA)
box(xs1[1], y1, w1, h1, "2. Pré-processamento",
    "ausentes: mediana / moda\nnuméricas: z-score\ncategóricas: one-hot", C_DATA)
box(xs1[2], y1, w1, h1, "3. K-means",
    "agrupa os alunos do treino\nem k clusters (n_clusters)\n= perfis de aluno", C_KMEANS)
box(xs1[3], y1, w1, h1, "4. Estratificação interna",
    "estratos = cluster × classe\n3 partições internas que\nrepresentam todos os perfis", C_KMEANS)
for x in xs1[:-1]:
    arrow(x + w1 + 0.4, y1 + h1 / 2, x + 40 - 0.4, y1 + h1 / 2)

# ------------------------------------------------------------------ row 2: genetic algorithm
fx, fy, fw, fh = 3, 22, 154, 44
ax.add_patch(FancyBboxPatch((fx, fy), fw, fh, boxstyle="round,pad=0.5,rounding_size=2.5",
                            fc="#fffaf2", ec=C_GA_EDGE, lw=2.0, ls="--"))
ax.text(fx + 2.5, fy + fh - 2.2, "5. Algoritmo genético: seleção de atributos + hiperparâmetros da árvore",
        ha="left", va="top", fontsize=12.5, fontweight="bold", color="#8a5a00")

# strata -> GA (inner folds)
arrow(140, y1 - 0.4, 140, fy + fh + 0.7, C_GREEN, lw=2.0)
ax.text(141.5, 69.2, "partições internas", fontsize=9, color="#2f6d26", va="center")

# chromosome
cx, cy = 8, 50
ax.text(cx, cy + 9.3, "Indivíduo (cromossomo)", fontsize=10.5, fontweight="bold", va="center")
bits = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
bw = 3.2
for k, b in enumerate(bits):
    ax.add_patch(Rectangle((cx + k * bw, cy + 1.5), bw, 5, fc="#4f81bd" if b else "#ffffff",
                           ec="#2b2b2b", lw=1.0))
    ax.text(cx + k * bw + bw / 2, cy + 4, str(b), ha="center", va="center", fontsize=9.5,
            color="white" if b else "#2b2b2b", fontweight="bold")
g0 = cx + len(bits) * bw + 1.5
for j, (lab, val) in enumerate([("max_depth", "6"), ("min_samples_leaf", "10")]):
    ax.add_patch(Rectangle((g0 + j * 11, cy + 1.5), 10, 5, fc="#f2c35b", ec="#2b2b2b", lw=1.0))
    ax.text(g0 + j * 11 + 5, cy + 4, val, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(g0 + j * 11 + 5, cy - 0.3, lab, ha="center", va="center", fontsize=8)
ax.text(cx + len(bits) * bw / 2, cy - 0.3, "máscara m (1 = usa o atributo)",
        ha="center", va="center", fontsize=8)

# fitness
ax.text(106, 56.5, r"$\mathrm{fitness}(m) = \overline{F1}_{\mathrm{interno}}(m) \;-\; \lambda \cdot \dfrac{\|m\|_1}{p}$",
        ha="center", va="center", fontsize=14)
ax.text(106, 50.3, "F1 médio da árvore nas 3 partições internas  −  penalidade pela fração de atributos\n"
        "(λ = feature_penalty, p = nº de atributos)",
        ha="center", va="center", fontsize=8.8, color="#444444", linespacing=1.35)

# GA cycle
by, bh, bwid = 31, 13, 26
steps = [
    (8, "População", "30 indivíduos\n(1 com todos os atributos)"),
    (38, "Avaliação", "árvore de decisão nas\npartições internas → fitness"),
    (68, "Seleção", "torneio entre\n3 indivíduos"),
    (98, "Cruzamento", "uniforme\n(taxa 0,8)"),
    (128, "Mutação", "inverte bits (taxa 1/p)\nsorteia genes (0,1)"),
]
for x, t, b in steps:
    box(x, by, bwid, bh, t, b, "#ffffff", C_GA_EDGE, title_size=10.5, body_size=8.6)
for k in range(len(steps) - 1):
    arrow(steps[k][0] + bwid + 0.4, by + bh / 2, steps[k + 1][0] - 0.4, by + bh / 2, C_GA_EDGE)

# chromosome -> population, fitness -> evaluation
arrow(cx + 13, cy - 1.6, cx + 13, by + bh + 0.5, C_GA_EDGE, lw=1.3)
arrow(78, 48.6, 56, by + bh + 0.5, C_GA_EDGE, lw=1.3)

# loop back: mutation -> population (new generation)
polyline_arrow([(141, by - 0.4), (141, 27), (21, 27), (21, by - 0.4)], C_GA_EDGE)
ax.text(81, 24.4, "nova geração  •  elitismo: os 2 melhores passam intactos  •  "
        "para após 25 gerações ou 8 sem melhora", ha="center", va="center", fontsize=9.2, color="#8a5a00")

# ------------------------------------------------------------------ row 3: final model
y3, h3 = 2, 15
box(14, y3, 38, h3, "6. Melhor indivíduo",
    "atributos selecionados m*\nmax_depth*, min_samples_leaf*", C_TREE)
box(62, y3, 40, h3, "7. Árvore de decisão final",
    "treinada em todo o treino do fold\nsó com os atributos m*\ne os hiperparâmetros *", C_TREE)
box(112, y3, 40, h3, "8. Previsão",
    "aplica a árvore no teste do fold\nevasão (1) ou não evasão (0)\n+ probabilidade (AUCs)", "#ececec")
arrow(33, fy - 0.6, 33, y3 + h3 + 0.4)
arrow(52.4, y3 + h3 / 2, 61.6, y3 + h3 / 2)
arrow(102.4, y3 + h3 / 2, 111.6, y3 + h3 / 2)

# ------------------------------------------------------------------ legend
lx = 14
for col, lab in [(C_DATA, "dados / pré-processamento"), (C_KMEANS, "não supervisionado (K-means)"),
                 (C_GA, "evolutivo (algoritmo genético)"), (C_TREE, "supervisionado (árvore)")]:
    ax.add_patch(Rectangle((lx, -4.6), 3, 2.2, fc=col, ec=C_EDGE, lw=0.8))
    ax.text(lx + 4, -3.5, lab, va="center", fontsize=9.5)
    lx += 36

fig.savefig(os.path.join(OUT, "evolvedtree_architecture.png"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "evolvedtree_architecture.svg"), bbox_inches="tight")
print("ok")
