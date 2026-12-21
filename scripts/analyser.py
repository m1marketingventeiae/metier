r"""Tests des hypothèses du dossier, sur les offres de data/resume.json.

Usage : python3 -W ignore scripts/analyser.py
Écrit data/analyses.json (les chiffres) et analyses.md (le compte rendu, à reprendre dans le dossier).

Questions testées :
  H1  Le retail paie-t-il moins que la direction commerciale, à niveau de poste égal ?
  H2  Le salaire affiché est-il plus élevé en Île-de-France ?
  H3  L'anglais est-il plus demandé dans les offres grands comptes que dans les offres magasin ?
  + ANOVA salaire × métier, corrélation expérience × salaire, régression qui réunit tout.

Chaque test : sa condition vérifiée, son résultat, sa taille d'effet, et ce qu'il ne permet pas de conclure.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

RACINE = Path(__file__).resolve().parent.parent
IDF = {"75", "77", "78", "91", "92", "93", "94", "95"}
MAGASIN = {"D1301", "D1302"}          # magasin de détail, boutique
GRANDS_COMPTES = {"D1402"}
SAL_MIN, SAL_MAX = 15_000, 200_000    # hors de cette plage : temps partiel non signalé ou erreur de saisie
SEUIL = 0.05


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def p_txt(p):
    return "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")


def nb(x, d=0):
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s


def charger():
    d = json.loads((RACINE / "data" / "resume.json").read_text(encoding="utf-8"))
    groupes = {m["code"]: m["groupe"] for m in d["metiers"]}
    libelles = {m["code"]: m["libelle"] for m in d["metiers"]}
    df = pd.DataFrame(d["offres"])
    df["groupe"] = df["rome"].map(groupes)
    df["retail"] = (df["groupe"] == "Retail & expérience client").astype(int)
    df["idf"] = df["dep"].isin(IDF).astype(int)
    df.loc[df["dep"].isna() | (df["dep"] == ""), "idf"] = np.nan
    df["anglais"] = df["outils"].apply(lambda o: int("Anglais" in o))
    df["salaire"] = (df["smin"] + df["smax"]) / 2
    return d["date"], df, libelles


def echantillon_salaires(df):
    """CDI, temps non partiel, salaire présent et plausible : la base de tous les tests de salaire."""
    base = df[(df["famille"] == "cdi") & (df["temps"] != "partiel") & df["salaire"].notna()]
    hors = base[(base["salaire"] < SAL_MIN) | (base["salaire"] > SAL_MAX)]
    s = base[(base["salaire"] >= SAL_MIN) & (base["salaire"] <= SAL_MAX)].copy()
    s["log_sal"] = np.log(s["salaire"])
    return s, len(df), len(base), len(hors)


def cohen_d(a, b):
    na, nb_ = len(a), len(b)
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb_ - 1) * b.var(ddof=1)) / (na + nb_ - 2))
    return (a.mean() - b.mean()) / sp


def deux_groupes(a, b, nom_a, nom_b):
    """Comparaison de deux moyennes : Levene pour la condition, Welch pour le test, Mann-Whitney en contrôle."""
    lev = stats.levene(a, b)
    t = stats.ttest_ind(a, b, equal_var=False)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "groupes": [nom_a, nom_b],
        "n": [int(len(a)), int(len(b))],
        "moyenne": [r(a.mean(), 0), r(b.mean(), 0)],
        "mediane": [r(a.median(), 0), r(b.median(), 0)],
        "ecart_type": [r(a.std(), 0), r(b.std(), 0)],
        "asymetrie": [r(stats.skew(a), 2), r(stats.skew(b), 2)],
        "levene_p": r(lev.pvalue, 4),
        "welch_t": r(t.statistic, 2), "welch_p": float(t.pvalue),
        "mann_whitney_p": float(mw.pvalue),
        "cohen_d": r(cohen_d(a, b), 2),
        "ecart_moyennes": r(a.mean() - b.mean(), 0),
    }


def taille_d(d):
    d = abs(d)
    return "négligeable" if d < 0.2 else "petit" if d < 0.5 else "moyen" if d < 0.8 else "grand"


def taille_v(v, ddl=1):
    # seuils de Cohen pour le V de Cramér, à ddl = 1
    return "négligeable" if v < 0.1 else "petit" if v < 0.3 else "moyen" if v < 0.5 else "grand"


def h3_anglais(df):
    # Seules les offres France Travail ont une description : ailleurs, l'anglais n'est jamais repérable.
    df = df[df["source"] == "France Travail"]
    sous = df[df["rome"].isin(MAGASIN | GRANDS_COMPTES)].copy()
    sous["type"] = np.where(sous["rome"].isin(GRANDS_COMPTES), "Grands comptes (D1402)", "Magasin (D1301, D1302)")
    tab = pd.crosstab(sous["type"], sous["anglais"])
    chi2, p, ddl, attendus = stats.chi2_contingency(tab, correction=False)
    v = math.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    parts = (sous.groupby("type")["anglais"].mean() * 100).round(1).to_dict()
    # sur les 7 métiers, pour situer
    tab7 = pd.crosstab(df["rome"], df["anglais"])
    chi7, p7, ddl7, att7 = stats.chi2_contingency(tab7)
    v7 = math.sqrt(chi7 / (tab7.values.sum() * (min(tab7.shape) - 1)))
    parts7 = (df.groupby("rome")["anglais"].mean() * 100).round(1).sort_values(ascending=False).to_dict()
    return {
        "tableau": {k: {str(c): int(n) for c, n in v_.items()} for k, v_ in tab.T.to_dict().items()},
        "part_anglais_pct": parts,
        "attendu_min": r(attendus.min(), 1),
        "chi2": r(chi2, 2), "ddl": int(ddl), "p": float(p), "v_cramer": r(v, 3),
        "odds_ratio": r((tab.iloc[0, 1] * tab.iloc[1, 0]) / (tab.iloc[0, 0] * tab.iloc[1, 1]), 2),
        "sept_metiers": {"chi2": r(chi7, 2), "ddl": int(ddl7), "p": float(p7), "v_cramer": r(v7, 3),
                         "attendu_min": r(att7.min(), 1), "part_anglais_pct": parts7},
    }


def anova_metiers(s):
    grp = [g["salaire"].values for _, g in s.groupby("rome")]
    lev = stats.levene(*grp)
    f = stats.f_oneway(*grp)
    kw = stats.kruskal(*grp)
    # eta² : part de la variance des salaires expliquée par le métier
    moy = s["salaire"].mean()
    sce = sum(len(g) * (g.mean() - moy) ** 2 for g in grp)
    sct = ((s["salaire"] - moy) ** 2).sum()
    # ANOVA de Welch (variances inégales)
    k = len(grp); n = np.array([len(g) for g in grp]); m = np.array([g.mean() for g in grp])
    w = n / np.array([g.var(ddof=1) for g in grp]); mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    fw = a / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    ddl2 = (k ** 2 - 1) / (3 * lam)
    pw = stats.f.sf(fw, k - 1, ddl2)
    par = s.groupby("rome")["salaire"].agg(["count", "mean", "median"]).sort_values("median", ascending=False)
    return {
        "levene_p": float(lev.pvalue),
        "f": r(f.statistic, 2), "p": float(f.pvalue),
        "welch_f": r(fw, 2), "welch_ddl": [k - 1, r(ddl2, 1)], "welch_p": float(pw),
        "kruskal_p": float(kw.pvalue),
        "eta2": r(sce / sct, 3),
        "par_metier": {c: {"n": int(x["count"]), "moyenne": r(x["mean"], 0), "mediane": r(x["median"], 0)}
                       for c, x in par.iterrows()},
    }


def correlation_experience(s):
    e = s[s["exp_ans"].notna()]          # en pratique : France Travail seul, la seule source qui donne l'expérience
    sp = stats.spearmanr(e["exp_ans"], e["salaire"])
    pe = stats.pearsonr(e["exp_ans"], e["log_sal"])
    return {"n": int(len(e)), "spearman_rho": r(sp.statistic, 3), "spearman_p": float(sp.pvalue),
            "pearson_r_log": r(pe.statistic, 3), "pearson_p": float(pe.pvalue),
            "manquants": int(s["exp_ans"].isna().sum())}


def regression(s):
    """log(salaire) ~ retail + IDF + niveau + source : chaque coefficient se lit « toutes choses égales par ailleurs »."""
    x = s[s["idf"].notna()].copy()
    x["niveau"] = pd.Categorical(x["niveau"], categories=["responsable", "assistant", "charge", "directeur", "autre"])
    x["source"] = pd.Categorical(x["source"], categories=["France Travail", "HelloWork", "Adzuna", "Indeed",
                                                           "Welcome to the Jungle"])
    m = smf.ols("log_sal ~ retail + idf + C(niveau) + C(source)", data=x).fit(cov_type="HC3")
    coefs = {}
    for nom in m.params.index:
        b = m.params[nom]
        lo, hi = m.conf_int().loc[nom]
        coefs[nom] = {"b": r(b, 4), "effet_pct": r((math.exp(b) - 1) * 100, 1),
                      "ic95_pct": [r((math.exp(lo) - 1) * 100, 1), r((math.exp(hi) - 1) * 100, 1)],
                      "p": float(m.pvalues[nom])}
    # le même modèle restreint à France Travail : la source la plus complète et la plus homogène
    ft = x[x["source"] == "France Travail"]
    m_ft = smf.ols("log_sal ~ retail + idf + C(niveau)", data=ft).fit(cov_type="HC3")
    ctrl = {k: {"effet_pct": r((math.exp(m_ft.params[k]) - 1) * 100, 1), "p": float(m_ft.pvalues[k])}
            for k in ("retail", "idf")}
    # avec l'expérience, sur les offres qui la donnent
    e = x[x["exp_ans"].notna() & (x["source"] == "France Travail")]
    m_e = smf.ols("log_sal ~ retail + idf + C(niveau) + exp_ans", data=e).fit(cov_type="HC3")
    ctrl_e = {k: {"effet_pct": r((math.exp(m_e.params[k]) - 1) * 100, 1), "p": float(m_e.pvalues[k])}
              for k in ("retail", "idf", "exp_ans")}
    return {"n": int(m.nobs), "r2": r(m.rsquared, 3), "r2_ajuste": r(m.rsquared_adj, 3),
            "f_p": float(m.f_pvalue), "coefficients": coefs,
            "controle_france_travail": {"n": int(m_ft.nobs), "r2": r(m_ft.rsquared, 3), **ctrl},
            "controle_experience": {"n": int(m_e.nobs), "r2": r(m_e.rsquared, 3), **ctrl_e}}


def h1_par_niveau(s):
    out = {}
    for niv in ["charge", "responsable", "directeur"]:
        g = s[s["niveau"] == niv]
        a, b = g[g["retail"] == 1]["salaire"], g[g["retail"] == 0]["salaire"]
        if len(a) >= 20 and len(b) >= 20:
            t = stats.ttest_ind(a, b, equal_var=False)
            out[niv] = {"n": [int(len(a)), int(len(b))], "mediane": [r(a.median(), 0), r(b.median(), 0)],
                        "moyenne": [r(a.mean(), 0), r(b.mean(), 0)], "welch_p": float(t.pvalue),
                        "cohen_d": r(cohen_d(a, b), 2)}
    return out


def verdict(p):
    return "rejetée" if p < SEUIL else "non rejetée"


def rediger(date, base, res):
    e, h1, h2, h3, an, co, rg = (res[k] for k in ("echantillon", "h1", "h2", "h3", "anova", "correlation", "regression"))
    c = rg["coefficients"]
    L = []
    w = L.append
    w(f"# Analyses : les hypothèses du dossier\n")
    w(f"Données : `data/resume.json`, extraction du **{date}**, {nb(base)} offres retenues après nettoyage. "
      f"Produit par `scripts/analyser.py` ; les chiffres bruts sont dans `data/analyses.json`. "
      f"Seuil de signification : 5 %.\n")
    w("## L'échantillon des tests de salaire\n")
    w(f"- On garde les **CDI** à temps plein ou non précisé : {nb(e['cdi_temps_plein'])} offres sur {nb(e['total'])}. "
      "Mélanger CDI, CDD, intérim et alternance comparerait des contrats, pas des métiers.")
    w(f"- Le salaire est le **milieu de la fourchette affichée**, en brut annuel. "
      f"{e['hors_plage']} offres hors de {nb(SAL_MIN)}–{nb(SAL_MAX)} € sont écartées "
      "(temps partiel non signalé ou erreur de saisie).")
    w(f"- Reste **{nb(e['n'])} offres**. La distribution des salaires est asymétrique à droite "
      f"(asymétrie {str(e['asymetrie']).replace('.', ',')}) : on teste aussi sur les rangs (Mann-Whitney, Kruskal-Wallis), "
      "et la régression se fait sur le logarithme du salaire.\n")

    w("## H1 : le retail paie moins que la direction commerciale\n")
    w("- **Variables** : salaire (quantitative), groupe de métiers (qualitative à 2 modalités) → **test t de Welch**.")
    w(f"- **Condition** : variances égales ? Levene {p_txt(h1['levene_p'])} → "
      f"{'variances différentes, d’où Welch plutôt que Student' if h1['levene_p'] < SEUIL else 'pas de différence de variance détectée ; Welch reste valable'}. "
      f"Normalité : effectifs de {nb(h1['n'][0])} et {nb(h1['n'][1])}, la moyenne est approximativement normale (théorème central limite).")
    w(f"- **Résultat** : retail {nb(h1['moyenne'][0])} € en moyenne (médiane {nb(h1['mediane'][0])} €), "
      f"direction commerciale {nb(h1['moyenne'][1])} € (médiane {nb(h1['mediane'][1])} €). "
      f"Écart {nb(h1['ecart_moyennes'])} €, t = {str(h1['welch_t']).replace('.', ',')}, {p_txt(h1['welch_p'])} ; "
      f"Mann-Whitney {p_txt(h1['mann_whitney_p'])}.")
    w(f"- **Taille d'effet** : d de Cohen = {str(h1['cohen_d']).replace('.', ',')}, effet **{taille_d(h1['cohen_d'])}**.")
    w("- **À niveau de poste égal** (Welch dans chaque niveau) :\n")
    w("| Niveau | n retail / commercial | Médiane retail | Médiane commercial | p | d |")
    w("|---|---|---|---|---|---|")
    for niv, x in res["h1_par_niveau"].items():
        w(f"| {niv} | {x['n'][0]} / {x['n'][1]} | {nb(x['mediane'][0])} € | {nb(x['mediane'][1])} € | "
          f"{p_txt(x['welch_p'])} | {str(x['cohen_d']).replace('.', ',')} |")
    w("")
    w(f"- **Toutes choses égales par ailleurs** (régression ci-dessous) : être dans le retail change le salaire de "
      f"**{str(c['retail']['effet_pct']).replace('.', ',')} %** (IC 95 % : {str(c['retail']['ic95_pct'][0]).replace('.', ',')} à "
      f"{str(c['retail']['ic95_pct'][1]).replace('.', ',')} %), {p_txt(c['retail']['p'])}.")
    w(f"- **H0 (pas de différence)** : {verdict(h1['welch_p'])}.\n")

    w("## H2 : le salaire affiché est plus élevé en Île-de-France\n")
    w("- **Variables** : salaire (quantitative), Île-de-France oui/non (qualitative à 2 modalités) → **test t de Welch**. "
      f"Offres sans département écartées.")
    w(f"- **Condition** : Levene {p_txt(h2['levene_p'])}. Effectifs {nb(h2['n'][0])} et {nb(h2['n'][1])}.")
    w(f"- **Résultat** : Île-de-France {nb(h2['moyenne'][0])} € (médiane {nb(h2['mediane'][0])} €), "
      f"hors Île-de-France {nb(h2['moyenne'][1])} € (médiane {nb(h2['mediane'][1])} €). "
      f"Écart {nb(h2['ecart_moyennes'])} €, t = {str(h2['welch_t']).replace('.', ',')}, {p_txt(h2['welch_p'])} ; "
      f"Mann-Whitney {p_txt(h2['mann_whitney_p'])}.")
    w(f"- **Taille d'effet** : d = {str(h2['cohen_d']).replace('.', ',')}, effet **{taille_d(h2['cohen_d'])}**.")
    w(f"- **Toutes choses égales par ailleurs** : Île-de-France **{str(c['idf']['effet_pct']).replace('.', ',')} %** "
      f"(IC 95 % : {str(c['idf']['ic95_pct'][0]).replace('.', ',')} à {str(c['idf']['ic95_pct'][1]).replace('.', ',')} %), {p_txt(c['idf']['p'])}.")
    w(f"- **H0 (pas de différence)** : {verdict(h2['welch_p'])}.\n")

    w("## H3 : l'anglais est plus demandé dans les offres grands comptes que dans les offres magasin\n")
    w("- **Variables** : anglais cité oui/non, type de poste grands comptes / magasin : deux qualitatives → **khi-deux d'indépendance**.")
    w("- **Offres France Travail seules** : les autres sources n'ont été relevées que par leur titre, sans description ; "
      "l'anglais n'y est donc jamais repérable, et les garder ferait dépendre le résultat de la source.")
    w(f"- **Condition** : effectif attendu minimal {str(h3['attendu_min']).replace('.', ',')} (≥ 5 requis) → "
      f"{'respectée' if h3['attendu_min'] >= 5 else 'NON respectée : utiliser le test exact de Fisher'}.")
    parts = h3["part_anglais_pct"]
    w("- **Résultat** : l'anglais est cité dans " + " ; ".join(f"{str(v).replace('.', ',')} % des offres {k}" for k, v in parts.items())
      + f". χ² = {str(h3['chi2']).replace('.', ',')}, ddl = {h3['ddl']}, {p_txt(h3['p'])}.")
    w(f"- **Taille d'effet** : V de Cramér = {str(h3['v_cramer']).replace('.', ',')}, effet **{taille_v(h3['v_cramer'])}** ; "
      f"rapport des chances (odds ratio) = {str(h3['odds_ratio']).replace('.', ',')}.")
    s7 = h3["sept_metiers"]
    w(f"- **Sur les 7 métiers** : χ² = {str(s7['chi2']).replace('.', ',')}, ddl = {s7['ddl']}, {p_txt(s7['p'])}, "
      f"V = {str(s7['v_cramer']).replace('.', ',')}. Part d'offres citant l'anglais : "
      + ", ".join(f"{k} {str(v).replace('.', ',')} %" for k, v in s7["part_anglais_pct"].items()) + ".")
    w(f"- **H0 (indépendance)** : {verdict(h3['p'])}.")
    w("- **Limite propre à H3** : « anglais » est repéré par mots-clés dans la description. Une offre peut l'exiger sans l'écrire, "
      "ou l'écrire sans l'exiger.\n")

    w("## ANOVA : le salaire selon les 7 métiers\n")
    w(f"- **Condition** : Levene {p_txt(an['levene_p'])} → "
      f"{'variances inégales : on lit l’ANOVA de Welch' if an['levene_p'] < SEUIL else 'variances homogènes'}.")
    w(f"- **Résultat** : ANOVA classique F = {str(an['f']).replace('.', ',')}, {p_txt(an['p'])} ; "
      f"ANOVA de Welch F = {str(an['welch_f']).replace('.', ',')}, {p_txt(an['welch_p'])} ; Kruskal-Wallis {p_txt(an['kruskal_p'])}.")
    w(f"- **Taille d'effet** : η² = {str(an['eta2']).replace('.', ',')}, le métier explique "
      f"{str(round(an['eta2'] * 100, 1)).replace('.', ',')} % de la variance des salaires.\n")
    w("| Métier | n | Moyenne | Médiane |")
    w("|---|---|---|---|")
    for code, x in an["par_metier"].items():
        w(f"| {code} {res['libelles'][code]} | {x['n']} | {nb(x['moyenne'])} € | {nb(x['mediane'])} € |")
    w("")

    w("## Corrélation : expérience demandée et salaire\n")
    w(f"- {nb(co['n'])} offres donnent une durée d'expérience ({nb(co['manquants'])} ne la donnent pas). "
      "Ce sont presque toutes des offres France Travail : les autres sources ne la donnent pas.")
    w(f"- **Spearman** (sur les rangs, robuste à l'asymétrie) : ρ = {str(co['spearman_rho']).replace('.', ',')}, {p_txt(co['spearman_p'])}. "
      f"Pearson sur log(salaire) : r = {str(co['pearson_r_log']).replace('.', ',')}, {p_txt(co['pearson_p'])}.")
    w(f"- Le carré du coefficient de Pearson donne la part de variance commune : r² = {str(round(co['pearson_r_log'] ** 2, 3)).replace('.', ',')}.\n")

    w("## Régression : tout réunir\n")
    w(f"Modèle : log(salaire) ~ retail + Île-de-France + niveau de poste + source. "
      f"Erreurs types robustes (HC3). n = {nb(rg['n'])}, R² = {str(rg['r2']).replace('.', ',')} "
      f"(ajusté {str(rg['r2_ajuste']).replace('.', ',')}), test global {p_txt(rg['f_p'])}.\n")
    w("Un coefficient b sur log(salaire) se lit : (e^b − 1) × 100 = variation du salaire en %, les autres variables fixées.\n")
    w("| Variable | Effet sur le salaire | IC 95 % | p |")
    w("|---|---|---|---|")
    noms = {"Intercept": None, "retail": "Retail (vs direction commerciale)", "idf": "Île-de-France (vs reste)"}
    for k, x in c.items():
        if k == "Intercept":
            continue
        nom = noms.get(k) or k.replace("C(niveau)[T.", "Niveau ").replace("C(source)[T.", "Source ").rstrip("]")
        w(f"| {nom} | {'+' if x['effet_pct'] > 0 else ''}{str(x['effet_pct']).replace('.', ',')} % | "
          f"{str(x['ic95_pct'][0]).replace('.', ',')} à {str(x['ic95_pct'][1]).replace('.', ',')} % | {p_txt(x['p'])} |")
    w("\nRéférences : niveau « responsable », source « France Travail ».\n")
    ft, ex = rg["controle_france_travail"], rg["controle_experience"]
    w("**Contrôles de robustesse** :")
    w(f"- France Travail seul (n = {nb(ft['n'])}, R² = {str(ft['r2']).replace('.', ',')}) : retail "
      f"{str(ft['retail']['effet_pct']).replace('.', ',')} % ({p_txt(ft['retail']['p'])}), Île-de-France "
      f"{str(ft['idf']['effet_pct']).replace('.', ',')} % ({p_txt(ft['idf']['p'])}).")
    w(f"- France Travail avec l'expérience demandée (n = {nb(ex['n'])}, R² = {str(ex['r2']).replace('.', ',')}) : retail "
      f"{str(ex['retail']['effet_pct']).replace('.', ',')} % ({p_txt(ex['retail']['p'])}), Île-de-France "
      f"{str(ex['idf']['effet_pct']).replace('.', ',')} % ({p_txt(ex['idf']['p'])}), chaque année d'expérience "
      f"{str(ex['exp_ans']['effet_pct']).replace('.', ',')} % ({p_txt(ex['exp_ans']['p'])}).\n")

    w("## Ce que ces tests ne permettent pas de conclure\n")
    w("- **Salaire affiché, pas salaire payé.** Seules les offres qui affichent un salaire sont gardées. "
      "Si les postes les mieux payés l'affichent moins souvent, les moyennes sont tirées vers le bas.")
    w("- **Milieu de fourchette.** Une fourchette large (« 30 000 à 60 000 € ») compte comme 45 000 €.")
    w("- **Pas de causalité.** Une différence entre groupes ne dit pas pourquoi : taille de l'entreprise, secteur ou "
      "variable non mesurée peuvent l'expliquer.")
    w("- **Échantillon non aléatoire.** France Travail plus des relevés partiels faits à la main "
      "(HelloWork, Adzuna, Indeed, Welcome to the Jungle). Les résultats valent pour ces offres, pas pour tout le marché.")
    w("- **Une seule date d'extraction.** À refaire sur l'extraction suivante pour voir si les résultats tiennent.")
    w("- **Sources inégales.** À métier, niveau et région égaux, les offres HelloWork, Adzuna et Welcome to the Jungle "
      "affichent des salaires nettement plus hauts que France Travail : ces sites ne publient pas les mêmes offres. "
      "La régression contrôle la source, et chaque résultat est vérifié sur France Travail seul.")
    w("- **Tests multiples.** Plusieurs tests au seuil de 5 % : un résultat juste sous le seuil est à lire avec prudence.")
    return "\n".join(L) + "\n"


def main():
    date, df, libelles = charger()
    s, total, base, hors = echantillon_salaires(df)
    res = {"date": date, "libelles": libelles,
           "echantillon": {"total": total, "cdi_temps_plein": base, "hors_plage": hors, "n": int(len(s)),
                           "asymetrie": r(stats.skew(s["salaire"]), 2)}}
    ret, com = s[s["retail"] == 1]["salaire"], s[s["retail"] == 0]["salaire"]
    res["h1"] = deux_groupes(ret, com, "Retail & expérience client", "Direction commerciale & international")
    res["h1_par_niveau"] = h1_par_niveau(s)
    g = s[s["idf"].notna()]
    res["h2"] = deux_groupes(g[g["idf"] == 1]["salaire"], g[g["idf"] == 0]["salaire"], "Île-de-France", "Hors Île-de-France")
    res["h3"] = h3_anglais(df)
    res["anova"] = anova_metiers(s)
    res["correlation"] = correlation_experience(s)
    res["regression"] = regression(s)
    (RACINE / "data" / "analyses.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (RACINE / "analyses.md").write_text(rediger(date, total, res), encoding="utf-8")
    print(f"Analyses du {date} : data/analyses.json et analyses.md écrits.")


if __name__ == "__main__":
    main()
