"""Shared pieces for the multi-hop experiment: two-hop items, prompt building,
GPU model loading and a residual-stream patch hook that works on several positions.

Two-hop item: "Milan is a city in a country whose capital is" -> Rome.
Hop 1 (hidden, never written): Milan -> Italy (the "bridge").
Hop 2: Italy -> capital -> Rome.
"""
import os, sys
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(__file__), "..", "..", "models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "qwen05": "Qwen/Qwen2.5-0.5B",
    "qwen15": "Qwen/Qwen2.5-1.5B",
    "smol360": "HuggingFaceTB/SmolLM2-360M",
}
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# country -> (bridge word as the J-lens reads it, capital, language, cities)
COUNTRIES = {
    "France": ("France", "Paris", "French", ["Lyon", "Marseille", "Nice", "Bordeaux", "Toulouse", "Strasbourg", "Lille", "Nantes"]),
    "Italy": ("Italy", "Rome", "Italian", ["Milan", "Venice", "Florence", "Naples", "Turin", "Bologna", "Genoa", "Palermo"]),
    "Japan": ("Japan", "Tokyo", "Japanese", ["Osaka", "Kyoto", "Hiroshima", "Nagoya", "Sapporo", "Yokohama", "Kobe", "Fukuoka"]),
    "China": ("China", "Beijing", "Chinese", ["Shanghai", "Guangzhou", "Shenzhen", "Chengdu", "Wuhan", "Nanjing", "Xi'an", "Hangzhou"]),
    "Germany": ("Germany", "Berlin", "German", ["Munich", "Hamburg", "Frankfurt", "Cologne", "Stuttgart", "Dresden", "Leipzig", "Düsseldorf"]),
    "Spain": ("Spain", "Madrid", "Spanish", ["Barcelona", "Seville", "Valencia", "Bilbao", "Malaga", "Granada", "Zaragoza", "Cordoba"]),
    "Russia": ("Russia", "Moscow", "Russian", ["Saint Petersburg", "Novosibirsk", "Kazan", "Vladivostok", "Yekaterinburg", "Sochi", "Omsk", "Samara"]),
    "Turkey": ("Turkey", "Ankara", "Turkish", ["Istanbul", "Izmir", "Antalya", "Bursa", "Konya", "Adana"]),
    "Greece": ("Greece", "Athens", "Greek", ["Thessaloniki", "Patras", "Heraklion", "Larissa"]),
    "Korea": ("Korea", "Seoul", "Korean", ["Busan", "Incheon", "Daegu", "Daejeon", "Gwangju"]),
    "Netherlands": ("Netherlands", "Amsterdam", "Dutch", ["Rotterdam", "Utrecht", "Eindhoven", "Groningen", "Haarlem"]),
    "Poland": ("Poland", "Warsaw", "Polish", ["Krakow", "Gdansk", "Wroclaw", "Poznan", "Lodz"]),
    "Portugal": ("Portugal", "Lisbon", "Portuguese", ["Porto", "Braga", "Coimbra", "Faro"]),
    "Austria": ("Austria", "Vienna", "German", ["Salzburg", "Innsbruck", "Graz", "Linz"]),
    "Egypt": ("Egypt", "Cairo", "Arabic", ["Alexandria", "Luxor", "Aswan", "Port Said"]),
    "India": ("India", "New Delhi", "Hindi", ["Mumbai", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Jaipur", "Pune"]),
    "Sweden": ("Sweden", "Stockholm", "Swedish", ["Gothenburg", "Malmo", "Uppsala"]),
    "Ireland": ("Ireland", "Dublin", "English", ["Cork", "Galway", "Limerick"]),
}

# Few-shot lines use countries that are not in the item set, so no answer can be copied.
SHOTS = {
    "capital": "Toronto is a city in a country whose capital is Ottawa.\n"
               "Melbourne is a city in a country whose capital is Canberra.\n",
    "language": "Rio de Janeiro is a city in a country whose official language is Portuguese.\n"
                "Melbourne is a city in a country whose official language is English.\n",
}
SHARED = " is a city in a country whose"          # identical text after the city in every prompt
REL_TAIL = {"capital": " capital is", "language": " official language is"}


def items():
    out = []
    for country, (bridge, capital, language, cities) in COUNTRIES.items():
        for c in cities:
            out.append({"city": c, "country": country, "bridge": bridge, "capital": capital, "language": language})
    return out


def answer_of(it, rel):
    return it["capital"] if rel == "capital" else it["language"]


# Qwen2.5-1.5B in float32 (6.2 GB) does not fit next to activations on an 8 GB GPU,
# so it runs in bfloat16 on the GPU. The two smaller models stay in float32.
HALF = {"qwen15"}


def load(short, dtype=None):
    if dtype is None:
        dtype = torch.bfloat16 if (short in HALF and DEV == "cuda") else torch.float32
    name = MODELS[short]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(DEV)
    model.eval()
    return tok, model


def encode(tok, rel, city, answer):
    """ids for SHOTS + city + SHARED + REL_TAIL + ' ' + answer.
    Returns dict with: ids, city_last (index of last city token), shared (list of
    indices of the SHARED span), ans_start, n_ans. None if tokenization is not
    prefix-stable."""
    shots = SHOTS[rel]
    p_city = shots + city
    p_shared = p_city + SHARED
    prompt = p_shared + REL_TAIL[rel]
    full = prompt + " " + answer
    t = lambda s: tok(s, add_special_tokens=True)["input_ids"]
    a, b, c, d = t(p_city), t(p_shared), t(prompt), t(full)
    if b[: len(a)] != a or c[: len(b)] != b or d[: len(c)] != c or len(d) == len(c):
        return None
    return {"ids": d, "city_last": len(a) - 1, "shared": list(range(len(a), len(b))),
            "ans_start": len(c), "n_ans": len(d) - len(c)}


# ---------------- more tasks (advanced experiments) ----------------
# Famous people -> country of birth -> capital. Same bridge countries as the city items.
PERSONS = {
    "France": ["Victor Hugo", "Claude Monet", "Edith Piaf", "Voltaire", "Louis Pasteur", "Coco Chanel"],
    "Italy": ["Leonardo da Vinci", "Michelangelo", "Galileo Galilei", "Dante Alighieri", "Luciano Pavarotti", "Giuseppe Verdi"],
    "Japan": ["Akira Kurosawa", "Hayao Miyazaki", "Haruki Murakami", "Yoko Ono", "Hideki Yukawa"],
    "China": ["Confucius", "Mao Zedong", "Yao Ming", "Lang Lang"],
    "Germany": ["Albert Einstein", "Ludwig van Beethoven", "Johann Sebastian Bach", "Karl Marx", "Angela Merkel", "Immanuel Kant"],
    "Spain": ["Pablo Picasso", "Salvador Dali", "Rafael Nadal", "Miguel de Cervantes", "Antonio Banderas"],
    "Russia": ["Leo Tolstoy", "Fyodor Dostoevsky", "Vladimir Putin", "Yuri Gagarin", "Pyotr Tchaikovsky"],
    "Austria": ["Wolfgang Amadeus Mozart", "Arnold Schwarzenegger", "Franz Schubert"],
    "Greece": ["Socrates", "Aristotle", "Plato"],
    "Poland": ["Frederic Chopin", "Marie Curie", "Nicolaus Copernicus"],
    "Netherlands": ["Vincent van Gogh", "Rembrandt", "Johan Cruyff"],
    "Sweden": ["Alfred Nobel", "Greta Garbo", "Zlatan Ibrahimovic"],
    "Ireland": ["James Joyce", "Oscar Wilde", "Bono"],
    "India": ["Mahatma Gandhi", "Rabindranath Tagore", "Sachin Tendulkar"],
    "Egypt": ["Mohamed Salah", "Omar Sharif"],
    "Portugal": ["Cristiano Ronaldo", "Vasco da Gama", "Jose Saramago"],
    "Korea": ["Ban Ki-moon", "Park Ji-sung"],
}

# task -> (few-shot lines, shared span after the subject, relation tail). The answer follows.
TASKS = {
    "city": ({"capital": SHOTS["capital"], "language": SHOTS["language"]}, SHARED, REL_TAIL),
    "person": ({"capital": "Celine Dion was born in a country whose capital is Ottawa.\n"
                           "Hugh Jackman was born in a country whose capital is Canberra.\n"},
               " was born in a country whose", {"capital": " capital is"}),
    # hop 1 alone: city -> country (used to diagnose failures)
    "hop1": ({"country": "Toronto is a city in the country of Canada.\n"
                         "Melbourne is a city in the country of Australia.\n"},
             " is a city in the country", {"country": " of"}),
}


def person_items():
    out = []
    for country, people in PERSONS.items():
        bridge, capital, language, _ = COUNTRIES[country]
        for p in people:
            out.append({"city": p, "country": country, "bridge": bridge, "capital": capital, "language": language})
    return out


def encode_task(tok, task, rel, subject, answer):
    """Like encode(), for any task in TASKS. 'city_last' is the last token of the subject."""
    shots, shared, tails = TASKS[task]
    p_sub = shots[rel] + subject
    p_shared = p_sub + shared
    prompt = p_shared + tails[rel]
    full = prompt + " " + answer
    t = lambda s: tok(s, add_special_tokens=True)["input_ids"]
    a, b, c, d = t(p_sub), t(p_shared), t(prompt), t(full)
    if b[: len(a)] != a or c[: len(b)] != b or d[: len(c)] != c or len(d) == len(c):
        return None
    return {"ids": d, "city_last": len(a) - 1, "shared": list(range(len(a), len(b))),
            "ans_start": len(c), "n_ans": len(d) - len(c)}


def first_token(tok, word):
    ids = tok(" " + word, add_special_tokens=False)["input_ids"]
    return ids[0], len(ids)


def pad_batch(encs, pad_id):
    L = max(len(e["ids"]) for e in encs)
    ids = torch.full((len(encs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(encs), L), dtype=torch.long)
    for i, e in enumerate(encs):
        ids[i, : len(e["ids"])] = torch.tensor(e["ids"])
        att[i, : len(e["ids"])] = 1
    return ids.to(DEV), att.to(DEV)


@torch.no_grad()
def greedy_hits(model, encs, pad_id, patch=None, B=32):
    """1 if greedy decoding reproduces the encoded answer (teacher-forcing check)."""
    out = []
    for b in range(0, len(encs), B):
        be = encs[b: b + B]
        ids, att = pad_batch(be, pad_id)
        if patch is not None:
            patch.batch = (b, b + len(be))
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        for i, e in enumerate(be):
            s, n = e["ans_start"], e["n_ans"]
            lg = model.lm_head(h[i, s - 1: s - 1 + n])
            tgt = torch.tensor(e["ids"][s: s + n], device=lg.device)
            out.append(int((lg.argmax(-1) == tgt).all()))
    return out


class MultiPatch:
    """Overwrite the residual stream after block (layer-1) (HF hidden_states[layer])
    at per-example positions with per-example vectors.
    plan[i] = (positions list, tensor [len(positions), d])."""

    def __init__(self, model, layer, plan):
        self.plan = plan
        self.batch = (0, 0)
        self.h = model.model.layers[layer - 1].register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if hs.shape[1] == 1:
            return out
        b0, b1 = self.batch
        for j, i in enumerate(range(b0, b1)):
            pos, vec = self.plan[i]
            hs[j, pos] = vec.to(hs.dtype).to(hs.device)
        return out

    def remove(self):
        self.h.remove()


def readout(model, x):
    """lm_head on x in the model's dtype, returned as float32 logits."""
    return model.lm_head(x.to(model.lm_head.weight.dtype)).float()


def final_norm(model, x):
    return model.model.norm(x.to(model.lm_head.weight.dtype))
