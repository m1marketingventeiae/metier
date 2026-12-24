# Analyses : les hypothèses du dossier

Données : `data/resume.json`, extraction du **2026-10-26**, 2 630 offres retenues après nettoyage. Produit par `scripts/analyser.py` ; les chiffres bruts sont dans `data/analyses.json`. Seuil de signification : 5 %.

## L'échantillon des tests de salaire

- On garde les **CDI** à temps plein ou non précisé : 2 249 offres sur 2 630. Mélanger CDI, CDD, intérim et alternance comparerait des contrats, pas des métiers.
- Le salaire est le **milieu de la fourchette affichée**, en brut annuel. 3 offres hors de 15 000–200 000 € sont écartées (temps partiel non signalé ou erreur de saisie).
- Reste **2 246 offres**. La distribution des salaires est asymétrique à droite (asymétrie 1,33) : on teste aussi sur les rangs (Mann-Whitney, Kruskal-Wallis), et la régression se fait sur le logarithme du salaire.

## H1 : le retail paie moins que la direction commerciale

- **Variables** : salaire (quantitative), groupe de métiers (qualitative à 2 modalités) → **test t de Welch**.
- **Condition** : variances égales ? Levene p = 0,048 → variances différentes, d’où Welch plutôt que Student. Normalité : effectifs de 1 441 et 805, la moyenne est approximativement normale (théorème central limite).
- **Résultat** : retail 39 838 € en moyenne (médiane 35 000 €), direction commerciale 49 240 € (médiane 45 000 €). Écart -9 402 €, t = -13,95, p < 0,001 ; Mann-Whitney p < 0,001.
- **Taille d'effet** : d de Cohen = -0,62, effet **moyen**.
- **À niveau de poste égal** (Welch dans chaque niveau) :

| Niveau | n retail / commercial | Médiane retail | Médiane commercial | p | d |
|---|---|---|---|---|---|
| charge | 202 / 399 | 33 000 € | 42 500 € | p < 0,001 | -0,64 |
| responsable | 966 / 245 | 34 200 € | 46 500 € | p < 0,001 | -0,69 |
| directeur | 204 / 128 | 42 500 € | 70 000 € | p < 0,001 | -1,41 |

- **Toutes choses égales par ailleurs** (régression ci-dessous) : être dans le retail change le salaire de **-24,8 %** (IC 95 % : -26,8 à -22,7 %), p < 0,001.
- **H0 (pas de différence)** : rejetée.

## H2 : le salaire affiché est plus élevé en Île-de-France

- **Variables** : salaire (quantitative), Île-de-France oui/non (qualitative à 2 modalités) → **test t de Welch**. Offres sans département écartées.
- **Condition** : Levene p = 0,003. Effectifs 515 et 1 680.
- **Résultat** : Île-de-France 46 332 € (médiane 42 500 €), hors Île-de-France 41 998 € (médiane 38 500 €). Écart 4 334 €, t = 5,25, p < 0,001 ; Mann-Whitney p < 0,001.
- **Taille d'effet** : d = 0,28, effet **petit**.
- **Toutes choses égales par ailleurs** : Île-de-France **8,8 %** (IC 95 % : 5,5 à 12,3 %), p < 0,001.
- **H0 (pas de différence)** : rejetée.

## H3 : l'anglais est plus demandé dans les offres grands comptes que dans les offres magasin

- **Variables** : anglais cité oui/non, type de poste grands comptes / magasin : deux qualitatives → **khi-deux d'indépendance**.
- **Offres France Travail seules** : les autres sources n'ont été relevées que par leur titre, sans description ; l'anglais n'y est donc jamais repérable, et les garder ferait dépendre le résultat de la source.
- **Condition** : effectif attendu minimal 10,8 (≥ 5 requis) → respectée.
- **Résultat** : l'anglais est cité dans 10,3 % des offres Grands comptes (D1402) ; 3,6 % des offres Magasin (D1301, D1302). χ² = 11,76, ddl = 1, p < 0,001.
- **Taille d'effet** : V de Cramér = 0,133, effet **petit** ; rapport des chances (odds ratio) = 3,07.
- **Sur les 7 métiers** : χ² = 103,82, ddl = 6, p < 0,001, V = 0,267. Part d'offres citant l'anglais : H1102 28,8 %, M1707 16,4 %, M1704 13,6 %, D1402 10,3 %, D1509 7,1 %, D1302 3,6 %, D1301 0,0 %.
- **H0 (indépendance)** : rejetée.
- **Limite propre à H3** : « anglais » est repéré par mots-clés dans la description. Une offre peut l'exiger sans l'écrire, ou l'écrire sans l'exiger.

## ANOVA : le salaire selon les 7 métiers

- **Condition** : Levene p < 0,001 → variances inégales : on lit l’ANOVA de Welch.
- **Résultat** : ANOVA classique F = 128,9, p < 0,001 ; ANOVA de Welch F = 182,23, p < 0,001 ; Kruskal-Wallis p < 0,001.
- **Taille d'effet** : η² = 0,257, le métier explique 25,7 % de la variance des salaires.

| Métier | n | Moyenne | Médiane |
|---|---|---|---|
| M1707 Stratégie commerciale | 455 | 52 971 € | 52 500 € |
| D1509 Management du réseau commercial de détail | 91 | 53 789 € | 48 500 € |
| D1402 Relation commerciale grands comptes et entreprises | 370 | 48 495 € | 47 250 € |
| H1102 Management et ingénierie d'affaires | 350 | 44 390 € | 43 250 € |
| M1704 Management relation clientèle (customer success) | 230 | 41 362 € | 41 500 € |
| D1301 Management de magasin de détail | 239 | 38 414 € | 35 500 € |
| D1302 Direction de boutique ou de point de vente | 511 | 31 065 € | 30 000 € |

## Corrélation : expérience demandée et salaire

- 1 246 offres donnent une durée d'expérience (1 000 ne la donnent pas). Ce sont presque toutes des offres France Travail : les autres sources ne la donnent pas.
- **Spearman** (sur les rangs, robuste à l'asymétrie) : ρ = 0,316, p < 0,001. Pearson sur log(salaire) : r = 0,381, p < 0,001.
- Le carré du coefficient de Pearson donne la part de variance commune : r² = 0,145.

## Régression : tout réunir

Modèle : log(salaire) ~ retail + Île-de-France + niveau de poste + source. Erreurs types robustes (HC3). n = 2 195, R² = 0,326 (ajusté 0,323), test global p < 0,001.

Un coefficient b sur log(salaire) se lit : (e^b − 1) × 100 = variation du salaire en %, les autres variables fixées.

| Variable | Effet sur le salaire | IC 95 % | p |
|---|---|---|---|
| Niveau assistant | -16,4 % | -22,4 à -10,1 % | p < 0,001 |
| Niveau charge | -7,0 % | -9,8 à -4,1 % | p < 0,001 |
| Niveau directeur | +23,3 % | 19,0 à 27,8 % | p < 0,001 |
| Niveau autre | +4,7 % | -2,2 à 12,0 % | p = 0,184 |
| Source HelloWork | +22,9 % | 19,3 à 26,6 % | p < 0,001 |
| Source Adzuna | +23,6 % | 18,0 à 29,5 % | p < 0,001 |
| Source Indeed | +1,7 % | -4,4 à 8,1 % | p = 0,593 |
| Source Welcome to the Jungle | +14,1 % | 7,2 à 21,5 % | p < 0,001 |
| Retail (vs direction commerciale) | -24,8 % | -26,8 à -22,7 % | p < 0,001 |
| Île-de-France (vs reste) | +8,8 % | 5,5 à 12,3 % | p < 0,001 |

Références : niveau « responsable », source « France Travail ».

**Contrôles de robustesse** :
- France Travail seul (n = 1 247, R² = 0,276) : retail -27,3 % (p < 0,001), Île-de-France 4,6 % (p = 0,036).
- France Travail avec l'expérience demandée (n = 1 230, R² = 0,334) : retail -23,5 % (p < 0,001), Île-de-France 2,4 % (p = 0,243), chaque année d'expérience 4,1 % (p < 0,001).

## Ce que ces tests ne permettent pas de conclure

- **Salaire affiché, pas salaire payé.** Seules les offres qui affichent un salaire sont gardées. Si les postes les mieux payés l'affichent moins souvent, les moyennes sont tirées vers le bas.
- **Milieu de fourchette.** Une fourchette large (« 30 000 à 60 000 € ») compte comme 45 000 €.
- **Pas de causalité.** Une différence entre groupes ne dit pas pourquoi : taille de l'entreprise, secteur ou variable non mesurée peuvent l'expliquer.
- **Échantillon non aléatoire.** France Travail plus des relevés partiels faits à la main (HelloWork, Adzuna, Indeed, Welcome to the Jungle). Les résultats valent pour ces offres, pas pour tout le marché.
- **Une seule date d'extraction.** À refaire sur l'extraction suivante pour voir si les résultats tiennent.
- **Sources inégales.** À métier, niveau et région égaux, les offres HelloWork, Adzuna et Welcome to the Jungle affichent des salaires nettement plus hauts que France Travail : ces sites ne publient pas les mêmes offres. La régression contrôle la source, et chaque résultat est vérifié sur France Travail seul.
- **Tests multiples.** Plusieurs tests au seuil de 5 % : un résultat juste sous le seuil est à lire avec prudence.
