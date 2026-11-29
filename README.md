<!-- À compléter avant le rendu : noms de l'équipe, de l'encadrante, établissement, année universitaire. -->

<p align="center">
  <img src="docs/img/banner.svg" alt="FOG·RL : orchestration d'un réseau fog par apprentissage par renforcement" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-%E2%89%A5%203.11-3776AB?logo=python&logoColor=white">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-simulateur-0f9d58">
  <img alt="Stable-Baselines3" src="https://img.shields.io/badge/Stable--Baselines3-PPO%20%C2%B7%20DQN%20%C2%B7%20A2C-6a4ce2">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-orchestrateur-009688?logo=fastapi&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
  <img alt="Prometheus" src="https://img.shields.io/badge/Prometheus-m%C3%A9triques-E6522C?logo=prometheus&logoColor=white">
  <img alt="Grafana" src="https://img.shields.io/badge/Grafana-tableau%20de%20bord-F46800?logo=grafana&logoColor=white">
  <img alt="Tailscale" src="https://img.shields.io/badge/Tailscale-r%C3%A9seau%20priv%C3%A9-242424?logo=tailscale&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-216-brightgreen">
</p>

<h1 align="center">Orchestration d'un réseau fog<br>par apprentissage par renforcement</h1>

> **En une phrase.** Dans un réseau *fog* (petites machines proches des utilisateurs, plus un cloud lointain), chaque requête doit être
> envoyée à la bonne machine : trop chargée, la requête attend ; trop loin, elle traîne ; trop gourmande, elle vide la batterie ou coûte
> cher. Nous apprenons à un **agent** (PPO, DQN ou A2C) à choisir cette machine, nous le comparons honnêtement à **5 heuristiques
> classiques**, puis nous le faisons tourner dans un **vrai prototype réparti sur 3 ordinateurs**, avec des interfaces web pour le voir
> décider en direct.

Projet de fin d'études — cahier des charges v2.0 (6 octobre 2026).

## Le projet en un coup d'œil

| Axe | En bref |
|---|---|
| 🎯 **Question** | Une politique de routage *apprise* réduit-elle latence et énergie par rapport aux heuristiques, et ce gain **tient-il sur un déploiement réel** ? |
| 🧠 **Agents** | PPO, DQN, A2C (Stable-Baselines3), entraînés par curriculum N0 → N3 |
| ⚖️ **Comparaison** | 8 politiques (3 apprises + 5 heuristiques) × 7 scénarios de trafic × 3 tailles de réseau × 5 graines, tests statistiques |
| 🧪 **Simulateur** | Environnement Gymnasium, **calibré sur des mesures réelles** de nos machines |
| 🖥️ **Prototype** | 3 PC hétérogènes (Dell i3, Lenovo Ryzen 5, G5 i7), 4 à 6 nœuds, reliés par Tailscale |
| ⏱️ **Décision** | ≈ 5 ms (P99 en local) pour un budget de 20 ms ; **repli automatique** si l'agent échoue |
| 👀 **Interfaces** | Un observatoire web (flux, courbes, explications de chaque décision, comparaison) + une page par machine |
| ✅ **Qualité** | 216 tests automatiques, ≈ 6 700 lignes de Python, intégration continue, graines et modèles traçables |

## Sommaire

1. [Le problème](#1-le-problème)
2. [Vue d'ensemble](#2-vue-densemble)
3. [La méthode](#3-la-méthode)
4. [Un simulateur calibré sur des mesures réelles](#4-un-simulateur-calibré-sur-des-mesures-réelles)
5. [Le prototype réel](#5-le-prototype-réel)
6. [Les interfaces web](#6-les-interfaces-web)
7. [Résultats](#7-résultats)
8. [Rigueur et reproductibilité](#8-rigueur-et-reproductibilité)
9. [Ce qui est validé, et ce qui reste à mesurer](#9-ce-qui-est-validé-et-ce-qui-reste-à-mesurer)
10. [Démarrage rapide](#10-démarrage-rapide)
11. [Structure du dépôt](#11-structure-du-dépôt)
12. [Perspectives](#12-perspectives)
13. [Documentation détaillée](#13-documentation-détaillée)

---

## 1. Le problème

Une application (capteurs, caméras, inférence légère) envoie un flux de requêtes de trois types :

| Type | Exemple | Délai à tenir |
|---|---|---|
| `light` | lecture d'un capteur | 100 ms |
| `medium` | traitement d'image | 300 ms |
| `heavy` | inférence (réseau de neurones) | 1 000 ms |

Quatre à six machines peuvent les traiter. Elles sont **volontairement très différentes** : un petit nœud sur batterie proche de l'utilisateur
(fogA), un nœud moyen (fogB), un nœud fog puissant sur secteur (fogC), et un cloud très puissant mais éloigné (80 ms de réseau) et payant.
Aucune règle simple n'est bonne partout : envoyer vers la machine la moins occupée ignore le réseau, la batterie et le type de requête.

**Question de recherche.** *Une politique de routage apprise réduit-elle la latence et l'énergie par rapport aux heuristiques classiques,
et ce gain se maintient-il sur un déploiement réel ?*

| Hypothèse | Énoncé |
|---|---|
| **H1** | −20 % de latence moyenne par rapport à Round-robin, à charge moyenne ou élevée |
| **H2** | −15 % d'énergie ou de coût, à latence comparable à Greedy |
| **H3** | Ces gains se conservent sur une trace jamais vue (Azure Functions) et sur le cluster réel |

---

## 2. Vue d'ensemble

Trois couches : **génération de charge**, **orchestration** (c'est elle qui décide) et **exécution** (les machines).

<p align="center">
  <img src="docs/img/architecture.svg" alt="Architecture logique : générateur de charge, orchestrateur, nœuds" width="100%">
</p>

<sub>Astuce : sur GitHub, cliquez sur un schéma ou une capture pour l'afficher en grand.</sub>

L'idée structurante : **le simulateur et le prototype réel partagent le même code** pour les politiques, le trafic, l'énergie et la
récompense. Seuls les « nœuds » changent (simulés dans un cas, vrais serveurs HTTP dans l'autre). Un agent entraîné en simulation peut
donc être branché tel quel dans l'orchestrateur, et les deux mondes se comparent à armes égales.

---

## 3. La méthode

<p align="center">
  <img src="docs/img/pipeline.svg" alt="Démarche en six étapes" width="100%">
</p>

### 3.1 Le problème posé à l'agent (MDP)

<p align="center">
  <img src="docs/img/boucle_rl.svg" alt="Boucle observation, action, récompense" width="100%">
</p>

| Élément | Définition |
|---|---|
| **Pas de décision** | l'arrivée d'une requête ; un épisode = 2 000 requêtes (5 000 à l'évaluation) |
| **Observation** | `4·N + 6` valeurs dans [0, 1] : pour chaque nœud, file d'attente, charge CPU lissée, latence réseau, batterie ; puis la requête (type, travail, échéance) et le débit d'arrivée. **22 valeurs** à 4 nœuds, **30** en disposition remplie (6 emplacements) |
| **Action** | discrète : *quel nœud traite la requête* ; une action vers un nœud absent ou en panne est masquée à l'inférence |
| **Récompense** | `r = −( w1·latence + w2·énergie + w3·coût + w4·[échéance ratée] + w5·[rejet] )`, poids de départ 1,0 · 0,5 · 0,3 · 2,0 · 5,0, étudiés par une **étude d'ablation** |
| **Garde-fou** | un rejet ne peut jamais être meilleur qu'une réponse tardive : l'agent n'a aucun intérêt à « jeter » des requêtes |

Spécification complète : [`docs/mdp.md`](docs/mdp.md).

### 3.2 Entraînement progressif (curriculum)

On ne confie pas d'emblée le problème complet à l'agent : chaque niveau valide **une** étape du raisonnement avant d'ajouter un terme.

| Niveau | Réseau | Trafic | Récompense | Ce qu'on vérifie |
|---|---|---|---|---|
| **N0** | 2 nœuds (un lent, un rapide) | faible | latence seule | l'agent privilégie le nœud rapide *(jalon G2)* |
| **N1** | 4 nœuds | moyen | + échéance + rejet | il bat Round-robin et Least-connections |
| **N2** | 4 nœuds | moyen + pics | + énergie, + coût | il arbitre latence / énergie / coût |
| **N3** | 3, 4 et 6 nœuds | 6 scénarios, **randomisation de domaine** | complète | modèles livrés ; la trace Azure est gardée pour le test H3 |

La *randomisation de domaine* (temps de service ±20 %, réseau ±30 %, débit ±20 %, batterie initiale 60–100 %) sert à rendre l'agent
robuste à l'écart inévitable entre simulateur et machines réelles.

### 3.3 Une évaluation qui ne triche pas

- **Mêmes requêtes pour tout le monde** : à graine égale, toutes les politiques reçoivent exactement la même suite de requêtes.
- **Graines séparées** : entraînement 0–99, évaluation ≥ 1 000. Jamais mélangées.
- **8 politiques** : Random, Round-robin, Least-connections, Seuils statiques, Greedy (5 heuristiques) + PPO, DQN, A2C.
- **Statistiques** : intervalles de confiance à 95 % (bootstrap) et test de Mann-Whitney (seuil p < 0,05).
- **Critères de recette chiffrés** dès le cahier des charges (latence, énergie, disponibilité, écart simulation / réel < 20 %).

### 3.4 Ce que l'agent apprend, et où

Les agents sont entraînés **hors ligne, dans le simulateur** : il y faut des milliers d'épisodes, impossibles à jouer sur de vraies machines
(plusieurs heures de calcul par entraînement, et des pannes ou des batteries vides qu'on ne peut pas provoquer à volonté). Dans
l'orchestrateur, la politique est **figée** : elle décide, elle n'apprend plus.

La qualité du transfert dépend donc de la **fidélité du simulateur**, d'où la calibration sur mesures réelles (section 4), la
randomisation de domaine et la comparaison simulation / réel (section 7). L'**apprentissage en ligne** sur le cluster réel est une
perspective, pas une fonctionnalité actuelle (section 12).

---

## 4. Un simulateur calibré sur des mesures réelles

Nous avons mesuré le temps de service de chaque type de requête sur nos machines (30 mesures par cas), puis ajusté le simulateur.

<p align="center">
  <img src="docs/img/mesures_vm.svg" alt="Temps de service mesurés sur les VM" width="100%">
</p>

<sub>Données : [`docs/mesures_service_vm1.csv`](docs/mesures_service_vm1.csv) et [`docs/mesures_service_vm2.csv`](docs/mesures_service_vm2.csv).
Ces mesures montrent l'hétérogénéité voulue : sur une requête lourde, fogA met ≈ 2,5 fois plus de temps que fogC.</sub>

Les profils des nœuds ([`configs/nodes/pool6.yaml`](configs/nodes/pool6.yaml)) fixent vitesse, serveurs, réseau, énergie et batterie ; ce sont des hypothèses de départ
que la calibration (`make calibrate`, `make calibration-fit`) corrige, avec pour critère des temps simulés à **±15 %** des mesures.

| Nœud | Vitesse | Serveurs | Réseau (RTT) | Puissance (repos → max) | Alimentation | Machine |
|---|---|---|---|---|---|---|
| fogA | 0,5 | 1 | 10 ms | 2,7 → 6,4 W | batterie simulée 120 J | PC1 |
| fogB | 1,0 | 1 | 20 ms | 5 → 15 W | batterie simulée 400 J | PC1 |
| fogC | 1,0 | 2 | 30 ms | 10 → 35 W | secteur | PC2 |
| cloud | 1,5 | 8 | 80 ms | — | secteur, **coût par requête** | PC3 |

L'énergie suit un modèle linéaire classique, `P = P_repos + (P_max − P_repos) × charge CPU`, **partagé à l'identique** par le simulateur et
le prototype. **Précision importante** : l'énergie et la batterie sont *simulées* (un PC portable n'a pas de capteur par conteneur) ; elles
servent à comparer des politiques, pas à mesurer des watts réels.

---

## 5. Le prototype réel

### 5.1 La vie d'une requête

```mermaid
sequenceDiagram
    autonumber
    participant G as Générateur de charge
    participant O as Orchestrateur :9000
    participant M as Moniteur (toutes les 200 ms)
    participant P as Politique (PPO ou heuristique)
    participant N as Nœud choisi
    G->>O: POST /route {type, work_ms, deadline_ms}
    O->>M: dernier état connu des nœuds
    M-->>O: file, CPU, RTT, batterie, disponibilité
    O->>P: observation (22 ou 30 valeurs) + masque d'actions
    alt réponse en moins de 20 ms
        P-->>O: action = nœud k
    else erreur, dépassement ou donnée invalide
        O->>O: repli sur Least-connections
    end
    O->>N: POST /process
    N-->>O: latence, énergie, coût
    O-->>G: nœud choisi, latence, délai tenu ou non
    O->>O: ligne JSON dans le journal + métriques Prometheus
```

### 5.2 Un système qui ne s'effondre pas quand quelque chose tombe

| Mécanisme | Ce qu'il garantit |
|---|---|
| **Budget de décision de 20 ms** et repli | si l'agent plante, dépasse le budget ou reçoit une mesure corrompue, la requête est routée par Least-connections au lieu d'échouer |
| **Disjoncteurs** (agent et nœuds) | un nœud qui échoue 2 fois est écarté, puis réintégré quand il répond de nouveau |
| **Remplacement à chaud** de la politique | on passe d'une heuristique à PPO sans redémarrer ni perdre une requête |
| **Contrat de modèle** (`contract.json`) | un modèle dont l'ordre des nœuds, la dimension ou la normalisation ne correspondent pas à la configuration est **refusé au chargement** ; la politique actuelle est conservée |
| **Injection de pannes** | couper un nœud, simuler un agent en erreur ou trop lent, pour vérifier le comportement en direct |
| **Journal JSONL** | une ligne par requête (état vu, action, latence, énergie, repli) : tout est rejouable et auditable |

```mermaid
stateDiagram-v2
    direction LR
    [*] --> EnService
    EnService --> HorsService: panne · batterie vide · 2 échecs
    HorsService --> EnService: rétabli · recharge · sonde OK
    EnService: En service
    HorsService: Hors service (requêtes évitées)
```

### 5.3 Déploiement sur 3 machines

<p align="center">
  <img src="docs/img/deploiement.svg" alt="Déploiement sur trois PC reliés par Tailscale" width="100%">
</p>

- **Docker Compose** par machine (images `fogrl-worker` et `fogrl`), limites CPU et mémoire par conteneur (cgroups) et latence réseau
  émulée (`tc netem`) pour reproduire des machines de puissances différentes ;
- **Tailscale** : un réseau privé chiffré entre les trois PC, sans toucher aux box ni ouvrir de ports sur Internet ;
- les fichiers Compose, Prometheus et Grafana sont **générés** par un script à partir des adresses des machines (`make compose`).

### 5.4 Supervision

Prometheus collecte les métriques de l'orchestrateur et de chaque nœud ; un tableau de bord Grafana est provisionné automatiquement
(`deploy/grafana/dashboards/fog-rl.json`). Notre observatoire web (section suivante) redessine **les mêmes données** et y ajoute ce
que Grafana ne montre pas : l'explication de chaque décision.

---

## 6. Les interfaces web

Deux interfaces **sans aucune dépendance** (Python seul, aucun `npm`) pour voir et piloter le système.

> 📸 *Captures prises sur une pile locale sans Docker (démonstration), scénario `low`, politique Least-connections, sur un environnement
> de développement très limité en CPU. Les chiffres affichés illustrent l'interface ; **ce ne sont pas des résultats** (voir section 7).*

### 6.1 L'observatoire (PC3)

`python3 scripts/ui_server.py --port 8090` puis `http://localhost:8090`. Huit onglets : Flux, Courbes, Distributions, Nœuds, Explorateur,
Comparaison, Grafana, Admin.

#### Flux : voir l'agent décider, requête par requête

Chaque point est une vraie requête ; son anneau final est vert si le délai est tenu, rouge sinon. La largeur d'un ruban est la part
du trafic envoyée à chaque machine. On pilote tout depuis le haut de la page : *qui décide* (règle simple ou agent RL), *le trafic*
(scénario, durée, graine) et *les pannes*.

<p align="center">
  <img src="docs/img/ui-flux.png" alt="Onglet Flux : requêtes en direct entre les types de requête, l'agent et les machines" width="100%">
</p>

#### « Pourquoi ce choix ? » : chaque décision est explicable

Cliquez n'importe quelle requête : on voit **exactement ce que le décideur voyait** au moment du choix (file, CPU, réseau, batterie,
disponibilité de chaque nœud), le nœud retenu, la décomposition de la latence (réseau, attente, calcul) et le verdict.

<p align="center">
  <img src="docs/img/ui-pourquoi.png" alt="Explication d'une décision de routage" width="100%">
</p>

#### Flux agrégés : où va chaque type de requête ?

Diagramme de Sankey (type → nœud → verdict), carte « qui reçoit quoi », treemap par machine et diagramme en cordes.

<p align="center">
  <img src="docs/img/ui-flux-sankey.png" alt="Sankey, carte de chaleur, treemap et diagramme en cordes" width="100%">
</p>

#### Courbes : la latence dans le temps

Médiane et queue de latence (p50, p95, p99) avec chaque requête en point (contour rouge = délai manqué), délais tenus par type de
requête, trafic (arrivées, servies, rejetées) et replis par seconde. La fenêtre (30 s, 60 s, le run entier…), le type de requête, les
nœuds et le lissage se règlent en haut de page.

<p align="center">
  <img src="docs/img/ui-courbes.png" alt="Onglet Courbes" width="100%">
</p>

#### Distributions : au-delà de la moyenne

Fonction de répartition de la latence, densités par nœud (ridgeline), carte de chaleur latence × temps, violons par nœud et par type,
origine de la latence (réseau, attente ou calcul), **équilibre de la charge** (courbe de Lorenz, indice de Jain) et délais tenus par type.

<p align="center">
  <img src="docs/img/ui-distrib.png" alt="Onglet Distributions" width="100%">
</p>

#### Nœuds : l'état de chaque machine

Trafic reçu, latence p95, file d'attente, CPU et batterie de chaque nœud, carte de chaleur dans le temps et disponibilité. Ici, la règle
simple épuise la petite batterie simulée de fogA (120 J) : le nœud tombe hors service (zone hachurée, bande rouge) à la fin du run.
C'est exactement le genre de situation qu'un agent qui *voit* la batterie dans son observation a la possibilité d'éviter.

<p align="center">
  <img src="docs/img/ui-noeuds.png" alt="Onglet Nœuds" width="100%">
</p>

#### Explorateur : chercher soi-même

Croisez deux grandeurs quelconques (taille de la requête, latence, file, CPU, réseau, énergie…), colorez par une troisième grandeur, sélectionnez
une zone pour la résumer, cliquez un point pour l'expliquer ; matrice de corrélations et coordonnées parallèles des requêtes.

<p align="center">
  <img src="docs/img/ui-explo.png" alt="Onglet Explorateur" width="100%">
</p>

#### Comparaison : départager les politiques

On superpose plusieurs runs (de la session ou des CSV du dossier `results/`, y compris ceux de la campagne réelle) et on choisit une
référence. Le tableau donne des **intervalles de confiance à 95 %** et marque le meilleur (✓) et le pire (✗) de chaque colonne ; un
**score pondéré** classe les politiques selon *vos* priorités (curseurs).

<p align="center">
  <img src="docs/img/ui-compare-table.png" alt="Comparaison : liste des runs, tournoi automatique, score pondéré et tableau comparatif" width="100%">
</p>

<p align="center">
  <img src="docs/img/ui-compare-graphs.png" alt="Comparaison : fonction de répartition, spectre des percentiles, violons et radar" width="100%">
</p>

<p align="center">
  <img src="docs/img/ui-compare-ecart.png" alt="Comparaison : écart à la référence et classement selon les priorités" width="100%">
</p>

### 6.2 L'onglet Admin : tout piloter sans ligne de commande

Générateur de charge avec **aperçu de chaque scénario** (forme du trafic, part de la capacité, requêtes attendues), suivi du run en direct,
campagne *politiques × graines*, remplacement de la politique, injection de pannes, état de chaque machine, journal des décisions,
téléchargement des CSV.

<p align="center">
  <img src="docs/img/ui-admin.png" alt="Onglet Admin : état de l'orchestrateur et scénarios de charge" width="100%">
</p>

<p align="center">
  <img src="docs/img/ui-admin-pilotage.png" alt="Admin : run en cours, campagne, orchestrateur et machines du déploiement" width="100%">
</p>

<p align="center">
  <img src="docs/img/ui-admin-journal.png" alt="Admin : journal des décisions et résultats enregistrés" width="100%">
</p>

### 6.3 Une page par machine

Chaque VM sert sa **propre interface** (`python3 scripts/vm_ui.py --vm vm1`, port 8100) : requêtes reçues par chaque nœud de la machine,
file, CPU, batterie et énergie simulées, courbes, charge de la machine (CPU, mémoire, réseau) et boutons de panne locaux. L'onglet Admin
de PC3 retrouve ces adresses et teste que chaque page répond.

<p align="center">
  <img src="docs/img/ui-vm.png" alt="Page de la VM1" width="100%">
</p>

---

## 7. Résultats

### 7.1 Jalon G2 : l'agent apprend bien quelque chose (test N0)

Réseau minimal (un nœud lent, un rapide), 100 000 pas d'entraînement, évaluation sur 30 graines indépendantes.

<p align="center">
  <img src="docs/img/resultat_n0.svg" alt="Latence moyenne par politique au test N0" width="80%">
</p>

PPO apprend à privilégier le nœud rapide **et à déborder vers le lent** quand il sature ; Round-robin et « toujours le nœud rapide » sont
**8 à 15 fois moins bons** (799 à 1 529 ms contre 101 ms) ; DQN (105 ms) et A2C (115 ms) apprennent aussi. Détail : [`docs/resultat_n0.md`](docs/resultat_n0.md).

### 7.2 La chaîne simulation → réel fonctionne

Sur la pile locale (vrais processus HTTP, un seul poste), l'écart de latence moyenne entre simulation et réel est de **0,4 à 1,6 %**
avec le **même classement** des politiques (Greedy < Least-connections < Round-robin) ; PPO est servi par l'orchestrateur avec une
décision au P99 ≈ **5 ms**, sans aucun repli. Ce test valide la **chaîne logicielle** ; la fidélité physique reste à établir sur les VM
(section 9).

### 7.3 Premier relevé sur le prototype

Charge `medium`, 60 s, graine 1001 (une seule graine : **résultat préliminaire**, à confirmer sur 3 répétitions) :

| Politique | Délais tenus |
|---|---|
| Least-connections | 61,6 % |
| **PPO** (modèle N3) | **90,5 %** |

<!-- TODO avant le rendu : indiquer les nœuds actifs de ce relevé et ajouter les graines 1002 et 1003. -->

### 7.4 Où en sont les critères du cahier des charges

| Critère | Cible | État |
|---|---|---|
| ENF-01 Décision au P99 | < 50 ms | ≈ 5 ms en local, à confirmer sur VM |
| ENF-02 Latence vs Round-robin | −20 % | outils prêts ; à constater avec les modèles N3 finaux |
| ENF-03 Énergie fog vs Seuils statiques | −15 % | idem |
| ENF-04 Disponibilité | ≥ 99 % | repli et disjoncteurs testés ; à mesurer en campagne réelle |
| ENF-07 Reproductibilité | commit + config + graine | ✅ `contract.json`, graines séparées, CI |
| ENF-08 Écart simulation / réel | < 20 %, même classement | < 2 % en local ; jalon G4 sur VM |

Matrice complète exigences → code → tests : [`docs/avancement.md`](docs/avancement.md).

---

## 8. Rigueur et reproductibilité

- **216 tests automatiques** : environnement Gymnasium (`check_env`), politiques, entraînement court de chaque algorithme, orchestrateur
  (repli, hot-swap, pannes, disjoncteurs), worker, générateur de charge (même graine = même suite), déploiement, et une **pile de vrais
  processus HTTP** sur un seul poste (`make local-smoke`).
- **Contrat de modèle** : chaque modèle embarque l'ordre des nœuds, la normalisation, les hyperparamètres, l'empreinte de
  l'environnement, le commit Git et les versions des bibliothèques.
- **Intégration continue** (`.github/workflows/ci.yml`) : tests rapides et lents, génération des fichiers de déploiement, validation de
  `docker compose config`, construction de l'image du worker et démarrage d'un conteneur.
- **Journal JSONL** de chaque décision et CSV de chaque run (mêmes colonnes en simulation et en réel).
- Les modèles, `runs/`, `results/` et `figures/` sont régénérables et ignorés par Git ; seul le modèle de démonstration
  `models/n3/ppo/seed0` est ajouté de force pour permettre de tester l'interface sans réentraîner.

---

## 9. Ce qui est validé, et ce qui reste à mesurer

Nous préférons une frontière nette à une promesse floue.

| ✅ Validé (tests automatiques, exécutés) | Comment |
|---|---|
| Simulateur, politiques, entraînement des 3 algorithmes, évaluation, statistiques | tests unitaires et d'intégration, `check_env`, entraînement court de chaque algorithme |
| Prototype (worker, orchestrateur, générateur de charge, calibration) | tests en mémoire **et** pile de vrais processus HTTP |
| Chaîne simulation → réel | campagne locale : écart 0,4 à 1,6 %, même classement |
| Fichiers de déploiement | structure testée, schéma Compose-spec validé, métriques du tableau de bord comparées aux expositions réelles |

| 🟡 Pas encore validé | Pourquoi / plan |
|---|---|
| Images Docker, `docker compose up`, `tc netem` sur nos machines | pas de démon Docker dans l'environnement de développement ; la CI construit l'image du worker et la démarre |
| Fidélité physique de la simulation | la pile locale émule vitesse et réseau avec **le même modèle** que le simulateur : elle valide le logiciel, pas la physique → jalon G4 sur les VM |
| Modèles finaux N3 (5 graines × 3 algorithmes) et recette ENF-02 / ENF-03 | plusieurs heures de calcul CPU : `make train-n3`, `make sim-full`, `make report` |
| Énergie et batterie | **simulées** (modèle linéaire), pas mesurées |
| Inférence ONNX MobileNetV2 | script prêt mais pas exécuté ; repli sur un calcul matriciel |
| Trace réelle Azure Functions | URL à vérifier ; une trace synthétique de même format est fournie |

---

## 10. Démarrage rapide

```bash
python -m venv venv && source venv/bin/activate                       # Windows : venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
make install                  # dépendances + installation du paquet en mode éditable
make test-fast                # tests rapides
make local-smoke              # prototype complet SANS Docker : workers + orchestrateur + générateur de charge
```

Sous Windows, travaillez dans **WSL** (Ubuntu) : `make`, les scripts `*.sh` et la pile locale l'exigent. `make help` liste toutes les cibles.

**Voir l'interface en deux minutes (sans Docker)** :

```bash
# Terminal 1 : la pile complète (4 nœuds + orchestrateur) ; l'URL de l'orchestrateur s'affiche
python3 scripts/local_stack.py --policy least_connections --decision-log logs/decisions.jsonl

# Terminal 2 : l'observatoire
python3 scripts/ui_server.py --orchestrator http://127.0.0.1:<port affiché> --port 8090
# puis ouvrir http://localhost:8090 → onglet Admin → choisir un scénario → « Lancer le run »
```

**Parcours de travail complet** :

```bash
make sim-baselines            # les 5 heuristiques sur tous les scénarios
make train-n1                 # contrôle : PPO/DQN/A2C doivent battre Round-robin et Least-connections
make train-n3                 # modèles livrés (3, 4 ou 6 nœuds, randomisation de domaine)
make sim-full && make report  # matrice complète puis critères de recette (ENF-02, ENF-03, H1, H2, OS-4)
python scripts/gen_compose.py --hosts vm1=IP1,vm2=IP2,vm3=IP3          # fichiers Compose / Prometheus / Grafana
# puis, sur les VM : make calibrate ; make calibration-fit DATA=… ; make campaign ; make compare
```

Le pas-à-pas (installation des VM, déploiement, tests d'exigences, dépannage) est dans [`docs/runbook.md`](docs/runbook.md).

---

## 11. Structure du dépôt

| Brique | Dossier | Rôle |
|---|---|---|
| Contrat MDP | `fogrl/state_spec.py`, `fogrl/reward.py` | observation, action, récompense |
| Simulateur | `fogrl/sim/` | environnement Gymnasium : files FIFO, énergie linéaire, batterie virtuelle, pannes, trafic |
| Politiques | `fogrl/policies/` | 5 heuristiques + DQN / PPO / A2C derrière la même interface `select` |
| Apprentissage | `fogrl/training/` | curriculum N0 → N3, Optuna, ablation des poids de récompense |
| Évaluation | `fogrl/evaluation/` | matrices d'expériences, statistiques, figures, rapport de recette, comparaison simulation / réel |
| Prototype réel | `fogrl/worker/`, `fogrl/orchestrator/`, `fogrl/loadgen/` | nœuds HTTP, orchestrateur (repli, hot-swap, journal), générateur de charge |
| Calibration | `fogrl/calibration/` | mesure des VM et ajustement du modèle de service |
| Déploiement | `fogrl/deploy/`, `docker/`, `scripts/` | Compose, Prometheus, Grafana, pile locale sans Docker |
| Interfaces | `scripts/ui_server.py`, `scripts/vm_ui.py` | observatoire (PC3) et page par machine |
| Configurations | `configs/` | nœuds, environnements, scénarios, entraînement, campagnes |
| Tests et docs | `tests/`, `docs/` | 216 tests ; architecture, MDP, runbook, décisions de conception |

---

## 12. Perspectives

- **Apprentissage en ligne** : réentraîner ou affiner la politique sur les journaux du cluster réel (aujourd'hui, la politique est figée à
  l'inférence et seule la *calibration* corrige le simulateur).
- **Boucle de recalibration automatique** : écart simulation / réel trop grand → nouvelle calibration → réentraînement.
- **Mesure d'énergie réelle** (compteurs matériels) au lieu du modèle linéaire.
- **Plus de nœuds** et d'autres profils matériels ; **inférence ONNX** réelle pour les requêtes lourdes.
- **Un seul agent pour plusieurs compromis** : politique conditionnée par le poids latence / énergie souhaité (l'étude d'ablation fournit déjà le front de Pareto).

---

## 13. Documentation détaillée

- [`docs/avancement.md`](docs/avancement.md) — matrice cahier des charges → code → tests, avec ce qui reste à mesurer sur les VM
- [`docs/runbook.md`](docs/runbook.md) — de l'installation à la recette, y compris les interfaces web
- [`docs/architecture.md`](docs/architecture.md) — composants, API HTTP, métriques, topologies
- [`docs/mdp.md`](docs/mdp.md) — état, action, récompense, transitions, curriculum
- [`docs/decisions.md`](docs/decisions.md) — décisions de conception (D1 à D12) et écarts justifiés par rapport au cahier des charges
- [`docs/infra.md`](docs/infra.md) et [`docs/profils.md`](docs/profils.md) — banc d'essai et profils des nœuds
- [`docs/resultat_n0.md`](docs/resultat_n0.md) — résultat du test N0
