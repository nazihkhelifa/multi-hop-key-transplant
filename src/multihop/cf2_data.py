"""Two-hop questions built from CounterFact one-hop facts that BOTH small models recall
(data/keys_qwen05.npz and data/keys_smol360.npz list the recalled facts).

hop 1 (CounterFact, known by both models)      hop 2 (gold below)
  P27  person  -> citizenship country     ->  capital | official language
  P17  place   -> country                 ->  capital | official language
  P495 work    -> country of creation     ->  capital | official language
  P176 product -> manufacturer company    ->  company's home country
  P178 product -> developer company       ->  company's home country
  P937 person  -> city of work            ->  country of that city
  P103 person  -> mother tongue           ->  country where it is mainly spoken
  P364 work    -> original language       ->  country where it is mainly spoken

Each item: subject, hop1 relation, hop2 kind, bridge (the hidden step), gold aliases.
Few-shot lines use entities whose bridge and answer are not test answers.

usage: python cf2_data.py <out.json>
"""
import sys, json
import numpy as np

ROOT = "../../"
US = ["United States", "the United States", "America", "the US", "the USA", "USA", "the U.S.", "U.S."]
UK = ["England", "the United Kingdom", "United Kingdom", "Britain", "Great Britain", "the UK", "UK"]

COUNTRY = {  # country -> (capital aliases, official-language aliases)
    "Finland": (["Helsinki"], ["Finnish", "Swedish"]), "India": (["New Delhi", "Delhi"], ["Hindi", "English"]),
    "Norway": (["Oslo"], ["Norwegian"]), "Iran": (["Tehran"], ["Persian", "Farsi"]), "Japan": (["Tokyo"], ["Japanese"]),
    "Spain": (["Madrid"], ["Spanish", "Castilian"]), "Poland": (["Warsaw"], ["Polish"]), "Sweden": (["Stockholm"], ["Swedish"]),
    "Brazil": (["Brasilia", "Brasília"], ["Portuguese"]), "Taiwan": (["Taipei"], ["Chinese", "Mandarin"]),
    "France": (["Paris"], ["French"]), "Israel": (["Jerusalem"], ["Hebrew"]), "Romania": (["Bucharest"], ["Romanian"]),
    "Pakistan": (["Islamabad"], ["Urdu", "English"]), "Bangladesh": (["Dhaka"], ["Bengali", "Bangla"]),
    "Italy": (["Rome"], ["Italian"]), "Turkey": (["Ankara"], ["Turkish"]), "Germany": (["Berlin"], ["German"]),
    "Venezuela": (["Caracas"], ["Spanish"]), "Russia": (["Moscow"], ["Russian"]),
    "Switzerland": (["Bern", "Berne"], ["German", "French", "Italian"]), "Argentina": (["Buenos Aires"], ["Spanish"]),
    "Canada": (["Ottawa"], ["English", "French"]), "Bolivia": (["Sucre", "La Paz"], ["Spanish"]),
    "Belgium": (["Brussels"], ["Dutch", "French", "German"]), "Egypt": (["Cairo"], ["Arabic"]),
    "Cuba": (["Havana"], ["Spanish"]), "Iraq": (["Baghdad"], ["Arabic", "Kurdish"]), "Nepal": (["Kathmandu"], ["Nepali"]),
    "Thailand": (["Bangkok"], ["Thai"]), "Ireland": (["Dublin"], ["Irish", "English"]),
    "Kenya": (["Nairobi"], ["Swahili", "English"]), "Malaysia": (["Kuala Lumpur"], ["Malay"]),
    "Scotland": (["Edinburgh"], ["English", "Scots", "Gaelic"]),
}
COMPANY = {
    "Ferrari": ["Italy"], "Toyota": ["Japan"], "Yamaha": ["Japan"], "Honda": ["Japan"], "BMW": ["Germany"],
    "Nokia": ["Finland"], "Apple": US, "Nintendo": ["Japan"], "Microsoft": US, "Renault": ["France"], "Chrysler": US,
    "Suzuki": ["Japan"], "Amazon": US, "Chevrolet": US, "Cadillac": US, "Sony": ["Japan"], "IBM": US, "Nissan": ["Japan"],
    "Volvo": ["Sweden"], "Intel": US, "Triumph": UK, "Porsche": ["Germany"], "Sega": ["Japan"],
    "Samsung": ["South Korea", "Korea"], "Bentley": UK, "Boeing": US, "Douglas": US, "Google": US, "Atari": US,
    "Dodge": US, "Adobe": US, "Yahoo": US,
}
CITY = {"Warsaw": ["Poland"], "Paris": ["France"], "Berlin": ["Germany"], "London": UK, "Amsterdam": ["the Netherlands", "Netherlands", "Holland"],
        "Barcelona": ["Spain"], "Beirut": ["Lebanon"], "Florence": ["Italy"], "Atlanta": US, "Madrid": ["Spain"],
        "Jerusalem": ["Israel"], "Moscow": ["Russia"]}
LANGUAGE = {"French": ["France"], "Korean": ["South Korea", "Korea"], "English": UK + US, "Russian": ["Russia"],
            "Dutch": ["the Netherlands", "Netherlands", "Holland", "Belgium"], "Spanish": ["Spain", "Mexico"],
            "Romanian": ["Romania"], "Italian": ["Italy"], "Japanese": ["Japan"], "Swedish": ["Sweden"], "Greek": ["Greece"],
            "German": ["Germany"], "Serbian": ["Serbia"], "Hindi": ["India"], "Tamil": ["India", "Sri Lanka"],
            "Finnish": ["Finland"], "Portuguese": ["Portugal", "Brazil"], "Hebrew": ["Israel"], "Chinese": ["China"],
            "Persian": ["Iran"]}

# (hop1 relation, hop2 kind) -> (template with {s}, few-shot lines, bridge table, how to get gold)
COMPS = {
    ("P27", "capital"): ("{s} has a citizenship from a country whose capital is",
                         "Hugh Jackman has a citizenship from a country whose capital is Canberra.\n"
                         "Nana Mouskouri has a citizenship from a country whose capital is Athens.\n"),
    ("P27", "language"): ("{s} has a citizenship from a country whose official language is",
                          "Hugh Jackman has a citizenship from a country whose official language is English.\n"
                          "Nana Mouskouri has a citizenship from a country whose official language is Greek.\n"),
    ("P17", "capital"): ("{s} is located in a country whose capital is",
                         "Uluru is located in a country whose capital is Canberra.\n"
                         "The Parthenon is located in a country whose capital is Athens.\n"),
    ("P17", "language"): ("{s} is located in a country whose official language is",
                          "Uluru is located in a country whose official language is English.\n"
                          "The Parthenon is located in a country whose official language is Greek.\n"),
    ("P495", "capital"): ("{s} was created in a country whose capital is",
                          "Vegemite was created in a country whose capital is Canberra.\n"
                          "Moussaka was created in a country whose capital is Athens.\n"),
    ("P495", "language"): ("{s} was created in a country whose official language is",
                           "Vegemite was created in a country whose official language is English.\n"
                           "Moussaka was created in a country whose official language is Greek.\n"),
    ("P176", "country"): ("{s} was developed by a company from the country of",
                          "Nespresso was developed by a company from the country of Switzerland.\n"
                          "The Lego brick was developed by a company from the country of Denmark.\n"),
    ("P178", "country"): ("{s} was created by a company from the country of",
                          "Nespresso was created by a company from the country of Switzerland.\n"
                          "The Lego brick was created by a company from the country of Denmark.\n"),
    ("P937", "country"): ("{s} found employment in a city in the country of",
                          "Margaret Atwood found employment in a city in the country of Canada.\n"
                          "Nicole Kidman found employment in a city in the country of Australia.\n"),
    ("P103", "country"): ("The mother tongue of {s} is mainly spoken in the country of",
                          "The mother tongue of Hans Christian Andersen is mainly spoken in the country of Denmark.\n"
                          "The mother tongue of Lech Walesa is mainly spoken in the country of Poland.\n"),
    ("P364", "country"): ("The original language of {s} is mainly spoken in the country of",
                          "The original language of The Ugly Duckling is mainly spoken in the country of Denmark.\n"
                          "The original language of Pan Tadeusz is mainly spoken in the country of Poland.\n"),
}
BRIDGE_TYPE = {"P27": "country", "P17": "country", "P495": "country", "P176": "company", "P178": "company",
               "P937": "city", "P103": "language", "P364": "language"}


def gold(rel, kind, bridge):
    if BRIDGE_TYPE[rel] == "country":
        if bridge not in COUNTRY: return None
        return COUNTRY[bridge][0] if kind == "capital" else COUNTRY[bridge][1]
    table = {"company": COMPANY, "city": CITY, "language": LANGUAGE}[BRIDGE_TYPE[rel]]
    return table.get(bridge)


def bridge_vocab(btype):
    return sorted({"country": COUNTRY, "company": COMPANY, "city": CITY, "language": LANGUAGE}[btype])


if __name__ == "__main__":
    facts = json.load(open(ROOT + "data/facts.json"))
    rec = {m: set(int(i) for i in np.load(ROOT + f"data/keys_{m}.npz")["fact_ids"]) for m in ("qwen05", "smol360")}
    out = []
    for f in facts:
        if f["id"] not in rec["qwen05"] or f["id"] not in rec["smol360"]:
            continue
        for (rel, kind), (tmpl, shots) in COMPS.items():
            if f["relation"] != rel:
                continue
            g = gold(rel, kind, f["answer"])
            if not g or f["answer"].lower() in f["subject"].lower():
                continue
            pre = tmpl.split("{s}")[0]
            out.append({"id": len(out), "fact_id": f["id"], "comp": f"{rel}-{kind}", "rel": rel, "kind": kind,
                        "btype": BRIDGE_TYPE[rel], "subject": f["subject"], "bridge": f["answer"],
                        "gold": g, "shots": shots, "prefix": shots + pre + f["subject"],
                        "prompt": shots + tmpl.format(s=f["subject"])})
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    from collections import Counter
    print(len(out), Counter(x["comp"] for x in out))
