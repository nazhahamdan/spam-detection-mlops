"""Nettoyage du texte, partage entre le pretraitement et (plus tard) l'API.

Regle d'or : la MEME fonction doit transformer les emails a l'entrainement
et en production. Sinon le modele voit a l'inference un format different de
celui sur lequel il a appris.
"""

import re

MAX_TEXT_LENGTH = 10_000   # les textes plus longs sont tronques
URL_TOKEN = "url"          # mot qui remplace chaque lien

_HTML = re.compile(r"<[^>]+>")

# Un lien = un prefixe (http : / / ou www .) suivi de morceaux de mots relies
# par des separateurs (. / ? & =). Marche sur du texte brut (http://a.com/b)
# et sur du texte deja tokenise (http : / / a . com / b).
_URL = re.compile(
    r"\b(?:https?\s*:\s*/\s*/|www\s*\.)"
    r"\s*[\w\-%~#@+]+"
    r"(?:\s*[./?&=]\s*[\w\-%~#@+]+)*"
)

_PUNCT = re.compile(r"([^\w\s])")
_ALPHA_DIGIT = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")
_SPACES = re.compile(r"\s+")


def clean_text(raw):
    """Renvoie (texte_nettoye, nombre_de_liens).

    Etapes : minuscules, suppression du HTML, comptage puis remplacement des
    liens par le mot "url", espaces autour de la ponctuation et entre lettres
    et chiffres (comme dans le dataset), troncature.
    """
    if not isinstance(raw, str):
        return "", 0

    text = raw.lower()
    text = _HTML.sub(" ", text)

    nb_urls = len(_URL.findall(text))
    text = _URL.sub(f" {URL_TOKEN} ", text)

    text = _PUNCT.sub(r" \1 ", text)
    text = _ALPHA_DIGIT.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()

    return text[:MAX_TEXT_LENGTH].rstrip(), nb_urls