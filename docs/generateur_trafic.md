# Générateur de trafic

Le module `fogrl/traffic.py` produit les séquences de requêtes. Il sert à la fois au simulateur
(`fogrl/sim`) et au générateur de charge réel (`fogrl/loadgen/generator.py`). EF-06 : même graine et
mêmes paramètres donnent exactement la même séquence (arrivées, types de requêtes, travail demandé).

Les scénarios sont décrits dans `configs/scenarios.yaml` ; les types de requêtes (light, medium, heavy,
travail en ms, échéance) dans `configs/requests.yaml`. Tous les temps de ce fichier sont en secondes.

## Scénarios

`load` est la fraction de la capacité théorique des nœuds fog actifs (le cloud est exclu) : au-dessus de
1,0, le fog sature et les requêtes débordent vers le cloud.

| Scénario | Modèle | Valeurs de départ |
| --- | --- | --- |
| `low` | Processus de Poisson | `load` = 0,35 |
| `medium` | Processus de Poisson | `load` = 0,65 |
| `high` | Processus de Poisson | `load` = 0,95 |
| `spikes` | MMPP à deux états (débit moyen = `load`) | `load` = 0,65 ; facteur bas 0,5 (durée moyenne 4 s), facteur haut 2,0 (durée moyenne 2 s) |
| `diurnal` | Intensité sinusoïdale | `load` = 0,65 ; amplitude 0,5 ; période 30 s |
| `flash_crowd` | Niveau de base, rampe, plateau, retour | `load` = 0,5 ; pic ×5 ; début à 5 s ; montée 3 s ; plateau 6 s ; retour 3 s |
| `azure` | Rejeu d'une trace Azure Functions 2019, remise à l'échelle | `load` = 0,65 ; une minute de trace = 0,5 s simulée |
| `smoke` | Processus de Poisson, très faible charge | `load` = 0,1 ; essais locaux et intégration continue |

Les processus non homogènes (MMPP, diurne, flash crowd, trace) sont générés de façon exacte : des arrivées
de taux 1 sont déformées par l'inverse du taux cumulé, constant par morceaux sur un pas de 50 ms.

## Reproductibilité

La graine alimente quatre générateurs indépendants : les arrivées, les types de requêtes, le travail
demandé et le profil de débit (états du MMPP, décalage de départ dans la trace). Modifier un paramètre
d'un scénario ne change donc pas les types ni le travail tirés avec la même graine.

## Nombre de requêtes ou durée

- `generate_stream` produit un nombre fixé de requêtes (simulateur, entraînement).
- `generate_stream_until` produit les requêtes qui arrivent avant une durée donnée (campagnes réelles,
  option `--duration` du générateur de charge).

## Rejeu d'une trace

Le dépôt contient un échantillon synthétique, `data/traces/azure_sample_synthetic.csv`. Pour la vraie trace :

```bash
bash scripts/download_azure_trace.sh 01   # jour 01 à 14
```

Le fichier obtenu est `data/traces/azure_functions_2019_d<jour>.csv` ; indiquez-le dans `trace_file` du
scénario `azure`. Format attendu : colonnes `HashOwner`, `HashApp`, `HashFunction`, `Trigger`, puis `1` à
`1440` (invocations par minute). Les fonctions sont additionnées minute par minute ; le profil est ramené
à un débit moyen de 1, avec un plancher à 5 % pour éviter les trous de plusieurs minutes, puis mis à
l'échelle de `load`. Le point de départ dans la trace dépend de la graine.

La licence, la version et la transformation de la trace publique doivent être consignées avec les
résultats. Le générateur ne télécharge rien automatiquement.

## Lancer du trafic réel

À la racine du dépôt, l'orchestrateur étant démarré :

```bash
python -m fogrl.loadgen.generator --scenario medium --duration 60 --seed 1000 --out results/medium_1000.csv
python -m fogrl.loadgen.generator --scenario spikes --duration 120 --seed 1001 --out results/spikes_1001.csv
```

Options : `--url` (orchestrateur, `http://localhost:9000` par défaut), `--env` (`configs/env/eval.yaml`),
`--configuration` (`n4`). Le fichier CSV contient une ligne par requête (nœud choisi, latence, échéance
tenue, repli, énergie, coût).
