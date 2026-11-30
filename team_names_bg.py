"""
team_names_bg.py - club names in Bulgarian, ONLY for showing them in app.py.

The data and all other scripts keep the football-data names (e.g. "Man United"), because the
APIs are matched by those. If a new club appears (promoted team), app.py shows its English
name until you add it here: "football-data name": "българско име".
"""
TEAM_NAMES_BG = {
    # England
    "Arsenal": "Арсенал", "Aston Villa": "Астън Вила", "Bournemouth": "Борнемут", "Brentford": "Брентфорд",
    "Brighton": "Брайтън", "Burnley": "Бърнли", "Chelsea": "Челси", "Coventry": "Ковънтри",
    "Crystal Palace": "Кристъл Палас", "Everton": "Евертън", "Fulham": "Фулъм", "Hull": "Хъл",
    "Ipswich": "Ипсуич", "Leeds": "Лийдс", "Leicester": "Лестър", "Liverpool": "Ливърпул", "Luton": "Лутън",
    "Man City": "Манчестър Сити", "Man United": "Манчестър Юнайтед", "Newcastle": "Нюкасъл",
    "Nott'm Forest": "Нотингам Форест", "Sheffield United": "Шефилд Юнайтед", "Southampton": "Саутхамптън",
    "Sunderland": "Съндърланд", "Tottenham": "Тотнъм", "West Ham": "Уест Хям", "Wolves": "Уулвърхамптън",
    # Spain
    "Alaves": "Алавес", "Almeria": "Алмерия", "Ath Bilbao": "Атлетик Билбао", "Ath Madrid": "Атлетико Мадрид",
    "Barcelona": "Барселона", "Betis": "Бетис", "Cadiz": "Кадис", "Celta": "Селта", "Elche": "Елче",
    "Espanol": "Еспаньол", "Getafe": "Хетафе", "Girona": "Жирона", "Granada": "Гранада",
    "La Coruna": "Депортиво Ла Коруня", "Las Palmas": "Лас Палмас", "Leganes": "Леганес", "Levante": "Леванте",
    "Malaga": "Малага", "Mallorca": "Майорка", "Osasuna": "Осасуна", "Oviedo": "Овиедо",
    "Real Madrid": "Реал Мадрид", "Santander": "Расинг Сантандер", "Sevilla": "Севиля", "Sociedad": "Реал Сосиедад",
    "Valencia": "Валенсия", "Valladolid": "Валядолид", "Vallecano": "Райо Валекано", "Villarreal": "Виляреал",
    # Germany
    "Augsburg": "Аугсбург", "Bayern Munich": "Байерн Мюнхен", "Bochum": "Бохум", "Darmstadt": "Дармщат",
    "Dortmund": "Борусия Дортмунд", "Ein Frankfurt": "Айнтрахт Франкфурт", "Elversberg": "Елферсберг",
    "FC Koln": "Кьолн", "Freiburg": "Фрайбург", "Hamburg": "Хамбургер", "Heidenheim": "Хайденхайм",
    "Hertha": "Херта", "Hoffenheim": "Хофенхайм", "Holstein Kiel": "Холщайн Кил", "Leverkusen": "Байер Леверкузен",
    "M'gladbach": "Борусия Мьонхенгладбах", "Mainz": "Майнц", "Paderborn": "Падерборн", "RB Leipzig": "РБ Лайпциг",
    "Schalke 04": "Шалке 04", "St Pauli": "Санкт Паули", "Stuttgart": "Щутгарт", "Union Berlin": "Унион Берлин",
    "Werder Bremen": "Вердер Бремен", "Wolfsburg": "Волфсбург",
    # Italy
    "Atalanta": "Аталанта", "Bologna": "Болоня", "Cagliari": "Каляри", "Como": "Комо", "Cremonese": "Кремонезе",
    "Empoli": "Емполи", "Fiorentina": "Фиорентина", "Frosinone": "Фрозиноне", "Genoa": "Дженоа", "Inter": "Интер",
    "Juventus": "Ювентус", "Lazio": "Лацио", "Lecce": "Лече", "Milan": "Милан", "Monza": "Монца",
    "Napoli": "Наполи", "Parma": "Парма", "Pisa": "Пиза", "Roma": "Рома", "Salernitana": "Салернитана",
    "Sampdoria": "Сампдория", "Sassuolo": "Сасуоло", "Spezia": "Специя", "Torino": "Торино",
    "Udinese": "Удинезе", "Venezia": "Венеция", "Verona": "Верона",
    # France
    "Ajaccio": "Аячо", "Angers": "Анже", "Auxerre": "Оксер", "Brest": "Брест", "Clermont": "Клермон",
    "Le Havre": "Хавър", "Le Mans": "Льо Ман", "Lens": "Ланс", "Lille": "Лил", "Lorient": "Лориен",
    "Lyon": "Лион", "Marseille": "Марсилия", "Metz": "Мец", "Monaco": "Монако", "Montpellier": "Монпелие",
    "Nantes": "Нант", "Nice": "Ница", "Paris FC": "Пари ФК", "Paris SG": "Пари Сен Жермен", "Reims": "Реймс",
    "Rennes": "Рен", "St Etienne": "Сент Етиен", "Strasbourg": "Страсбург", "Toulouse": "Тулуза",
    "Troyes": "Троа",
}


def bg(name):
    """Bulgarian name of a club, or the original name if it is not in the list yet."""
    return TEAM_NAMES_BG.get(name, name)
