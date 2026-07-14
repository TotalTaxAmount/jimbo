use balatro_rs::game::Game;

use crate::balatrobot::jsonrpc::RpcClient;

pub mod jsonrpc;
pub struct BalatroBot {
    rpc: RpcClient,
}

impl BalatroBot {
    pub fn new(ip: &str, port: u16) -> Self {
        Self {
            rpc: RpcClient::new(ip, port),
        }
    }

    pub async fn return_to_menu(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.rpc.call("menu", serde_json::json!({})).await?;
        Ok(())
    }

    pub async fn get_gamestate(&self) -> Result<Game, Box<dyn std::error::Error + Send + Sync>> {
        let raw_state = self.rpc.call("gamestate", serde_json::json!({})).await?;
        parser::parse_gamestate(raw_state)
    }

    pub async fn play_hand(
        &self,
        indices: &[usize],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.rpc
            .call("play", serde_json::json!({ "cards": indices }))
            .await?;
        Ok(())
    }

    pub async fn discard_hand(
        &self,
        indices: &[usize],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.rpc
            .call("discard", serde_json::json!({ "cards": indices }))
            .await?;
        Ok(())
    }

    pub async fn start_run(
        &self,
        stake: &str,
        deck: &str,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.return_to_menu().await?;

        let params = serde_json::json!({ "stake": stake, "deck": deck });
        self.rpc.call("start", params).await?;
        Ok(())
    }
}

mod parser {

    use balatro_rs::{
        ante::Ante,
        card::{Card, Edition, Enhancement, Seal, Suit},
        config::Config,
        consumable::Consumable,
        game::Game,
        joker::{
            Banner, BusinessCard, CleverJoker, EvenSteven, GluttonousJoker, GreedyJoker, HalfJoker,
            Jokers::{self},
            JollyJoker, LustyJoker, OddTodd, Scholar, SlyJoker, WrathfulJoker, ZanyJoker,
        },
        pack::{Pack, PackCategory, PackSize},
        planet::{Planetarium, Planets},
        stage::{
            Blind,
            Stage::{self},
        },
    };
    use log::{error, warn};
    use serde::{Deserialize, Serialize};
    use serde_json::Value;

    // balatro-rs Planetarium
    #[derive(Debug, Clone, Copy, Deserialize, Serialize)]
    struct RawLevel {
        pub level: usize,
        pub chips: usize,
        pub mult: usize,
        #[serde(rename(deserialize = "played", serialize = "plays"))]
        pub plays: usize,
    }

    impl Default for RawLevel {
        fn default() -> Self {
            Self {
                level: Default::default(),
                chips: Default::default(),
                mult: Default::default(),
                plays: Default::default(),
            }
        }
    }

    #[derive(Debug, Clone, Copy, Deserialize, Serialize)]
    struct RawPlanetarium {
        #[serde(rename(deserialize = "High Card", serialize = "highcard"))]
        highcard: RawLevel,

        #[serde(rename(deserialize = "Pair", serialize = "onepair"))]
        onepair: RawLevel,

        #[serde(rename(deserialize = "Two Pair", serialize = "twopair"))]
        twopair: RawLevel,

        #[serde(rename(deserialize = "Three of a Kind", serialize = "threeofkind"))]
        threeofkind: RawLevel,

        #[serde(rename(deserialize = "Straight", serialize = "straight"))]
        straight: RawLevel,

        #[serde(rename(deserialize = "Flush", serialize = "flush"))]
        flush: RawLevel,

        #[serde(rename(deserialize = "Full House", serialize = "fullhouse"))]
        fullhouse: RawLevel,

        #[serde(rename(deserialize = "Four of a Kind", serialize = "fourofkind"))]
        fourofkind: RawLevel,

        #[serde(rename(deserialize = "Straight Flush", serialize = "straightflush"))]
        straightflush: RawLevel,

        #[serde(rename(deserialize = "Royal Flush", serialize = "royalflush"), default)]
        royalflush: RawLevel,

        #[serde(rename(deserialize = "Five of a Kind", serialize = "fiveofkind"))]
        fiveofkind: RawLevel,

        #[serde(rename(deserialize = "Flush House", serialize = "flushhouse"))]
        flushhouse: RawLevel,

        #[serde(rename(deserialize = "Flush Five", serialize = "flushfive"))]
        flushfive: RawLevel,
    }

    impl TryFrom<RawPlanetarium> for Planetarium {
        type Error = serde_json::Error;

        fn try_from(value: RawPlanetarium) -> Result<Self, Self::Error> {
            let json_value = serde_json::to_value(value)?;
            let planetarium: Planetarium = serde_json::from_value(json_value)?;

            Ok(planetarium)
        }
    }

    #[derive(Debug, Clone, Deserialize, Serialize)]
    struct RawBlinds {
        pub small: RawBlind,
        pub big: RawBlind,
        pub boss: RawBlind,
    }

    #[derive(Debug, Clone, Deserialize, Serialize)]
    struct RawBlind {
        pub effect: String,
        pub name: String,
        pub score: u64,
        pub status: String,
        pub tag_effect: String,
        pub tag_name: String,

        #[serde(rename = "type")]
        pub blind_type: String,
    }

    #[derive(Debug, Clone, Deserialize, Serialize)]
    struct RawItem {
        pub key: String,
        pub set: String,
        pub id: usize,
        pub modifier: RawModifier,
        pub state: RawState,
    }

    #[derive(Debug, Clone, Deserialize, Serialize)]
    struct RawModifier {
        #[serde(default = "default_edition")]
        pub edition: String,
        #[serde(default)]
        pub enhancement: String,
        #[serde(default)]
        pub seal: String,
    }

    #[derive(Debug, Clone, Deserialize, Serialize)]
    struct RawState {
        #[serde(default)]
        pub highlight: bool,
    }

    fn default_edition() -> String {
        "BASE".to_string()
    }

    impl TryFrom<RawItem> for Jokers {
        type Error = String;

        fn try_from(value: RawItem) -> Result<Self, Self::Error> {
            if value.set != "JOKER" {
                return Err(format!("Wrong set for joker: {}", value.set).into());
            }
            let edition = match value.modifier.edition.as_str() {
                "BASE" => Edition::Base,
                "FOIL" => Edition::Foil,
                "HOLO" => Edition::Holographic,
                "POLY" => Edition::Polychrome,
                "NEGATIVE" => Edition::Negative,
                e => return Err(format!("Unknown edition: {}", e)),
            };

            match value.key.as_str() {
                "j_banner" => Ok(Jokers::Banner(Banner { edition })),
                "j_greedy_joker" => Ok(Jokers::GreedyJoker(GreedyJoker { edition })),
                "j_lusty_joker" => Ok(Jokers::LustyJoker(LustyJoker { edition })),
                "j_wrathful_joker" => Ok(Jokers::WrathfulJoker(WrathfulJoker { edition })),
                "j_gluttenous_joker" => Ok(Jokers::GluttonousJoker(GluttonousJoker { edition })),
                "j_odd_todd" => Ok(Jokers::OddTodd(OddTodd { edition })),
                "j_even_steven" => Ok(Jokers::EvenSteven(EvenSteven { edition })),
                "j_zany" => Ok(Jokers::ZanyJoker(ZanyJoker { edition })),
                "j_clever" => Ok(Jokers::CleverJoker(CleverJoker { edition })),
                "j_jolly" => Ok(Jokers::JollyJoker(JollyJoker { edition })),
                "j_half" => Ok(Jokers::HalfJoker(HalfJoker { edition })),
                "j_sly" => Ok(Jokers::SlyJoker(SlyJoker { edition })),
                "j_scholar" => Ok(Jokers::Scholar(Scholar { edition })),

                // "j_erosion" => Ok(Jokers::)
                // "j_flash" => Ok(Jokers:)
                j => {
                    warn!("Unknown joker: {}", j);
                    Ok(Jokers::BusinessCard(BusinessCard { edition })) // Keep edition stuff
                }
            }
        }
    }

    impl TryFrom<RawItem> for Consumable {
        type Error = String;

        fn try_from(value: RawItem) -> Result<Self, Self::Error> {
            if value.set != "PLANET" && value.set != "TARROT" {
                return Err(format!("Wrong set for consumable: {}", value.set));
            }
            match value.key.to_ascii_lowercase().as_str() {
                "c_pluto" => Ok(Consumable::Planet(Planets::Pluto)),
                "c_mercury" => Ok(Consumable::Planet(Planets::Mercury)),
                "c_uranus" => Ok(Consumable::Planet(Planets::Uranus)),
                "c_venus" => Ok(Consumable::Planet(Planets::Venus)),
                "c_saturn" => Ok(Consumable::Planet(Planets::Saturn)),
                "c_jupiter" => Ok(Consumable::Planet(Planets::Jupiter)),
                "c_earth" => Ok(Consumable::Planet(Planets::Earth)),
                "c_mars" => Ok(Consumable::Planet(Planets::Mars)),
                "c_neptune" => Ok(Consumable::Planet(Planets::Neptune)),
                "c_planetx" => Ok(Consumable::Planet(Planets::PlanetX)),
                "c_ceres" => Ok(Consumable::Planet(Planets::Ceres)),
                "c_eris" => Ok(Consumable::Planet(Planets::Eris)),

                l => Err(format!("Unknown consumable {}", l).into()),
            }
        }
    }

    impl TryFrom<RawItem> for Pack {
        type Error = String;

        fn try_from(value: RawItem) -> Result<Self, Self::Error> {
            if value.set != "BOOSTER" {
                return Err(format!("Wrong set for pack: {}", value.set).into());
            }

            match value.key.as_str() {
                "p_arcana_normal_3" => Ok(Pack {
                    category: PackCategory::Arcana,
                    size: PackSize::Normal,
                    contents: vec![],
                }), // TODO get content into here
                k => Err(format!("Unknown key {}", k).into()),
            }
        }
    }

    impl TryFrom<RawItem> for Card {
        type Error = String;

        fn try_from(value: RawItem) -> Result<Self, Self::Error> {
            if value.set != "DEFAULT" && value.set != "ENHANCED" {
                return Err(format!("Wrong set for card: {}", value.set).into());
            }

            if let Some((raw_suit, raw_value)) = value.key.split_once('_') {
                let suit = match raw_suit {
                    "S" => Suit::Spade,
                    "D" => Suit::Diamond,
                    "H" => Suit::Heart,
                    "C" => Suit::Club,
                    s => return Err(format!("Unknown suit: {}", s).into()),
                };

                let _value = match raw_value {
                    "2" => balatro_rs::card::Value::Two,
                    "4" => balatro_rs::card::Value::Four,
                    "3" => balatro_rs::card::Value::Three,
                    "5" => balatro_rs::card::Value::Five,
                    "6" => balatro_rs::card::Value::Six,
                    "7" => balatro_rs::card::Value::Seven,
                    "8" => balatro_rs::card::Value::Eight,
                    "9" => balatro_rs::card::Value::Nine,
                    "T" => balatro_rs::card::Value::Ten,
                    "J" => balatro_rs::card::Value::Jack,
                    "Q" => balatro_rs::card::Value::Queen,
                    "K" => balatro_rs::card::Value::King,
                    "A" => balatro_rs::card::Value::Ace,
                    v => return Err(format!("Unknown card value: {}", v).into()),
                };

                let card = Card::new(_value, suit); // Keep id in sync, may need to map to balatro id later, or just set here?

                let enhancement: Option<Enhancement> = match value.modifier.enhancement.as_str() {
                    "STONE" => Some(Enhancement::Stone),
                    "LUCKY" => Some(Enhancement::Lucky),
                    "" => None,
                    e => {
                        warn!("Unknown enhancement: {}", e);
                        None
                    }
                };

                let edition: Edition = match value.modifier.edition.as_str() {
                    _ => Edition::Base,
                };

                let seal: Option<Seal> = match value.modifier.seal.as_str() {
                    _ => None,
                };

                return Ok(Self {
                    value: _value,
                    suit,
                    id: card.id,
                    edition,
                    enhancement,
                    seal,
                    face_card_override: false,
                });
            }

            Err("Invalid key".into())
        }
    }

    #[derive(Debug, Clone, Copy, Serialize, Deserialize)]
    struct RawRound {
        chips: usize,
        discards_left: usize,
        discards_used: usize,
        hands_left: usize,
        hands_played: usize,
        reroll_cost: usize,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct RawAvailable {
        cards: Vec<(Card, bool)>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct RawDeck {
        cards: Vec<Card>,
    }

    pub fn parse_gamestate(raw: Value) -> Result<Game, Box<dyn std::error::Error + Send + Sync>> {
        let mut config = Config::new();

        config.seed_str = Some(serde_json::from_value(raw["seed"].clone())?);
        let mut game: Game = Game::new(config);

        game.money = serde_json::from_value(raw["money"].clone())?;
        game.round = serde_json::from_value(raw["round_num"].clone())?;

        let round: RawRound = serde_json::from_value(raw["round"].clone())?;

        game.reroll_cost = round.reroll_cost;
        game.plays = round.hands_left;
        game.discards = round.discards_left;

        game.ante_current = match serde_json::from_value::<u8>(raw["ante_num"].clone())? {
            0 => Ante::Zero,
            1 => Ante::One,
            2 => Ante::Two,
            3 => Ante::Three,
            4 => Ante::Four,
            5 => Ante::Five,
            6 => Ante::Six,
            7 => Ante::Seven,
            8 => Ante::Eight,
            a => {
                return Err(format!("Invalid ante: {}", a).into());
            }
        };

        let blinds: RawBlinds = serde_json::from_value(raw["blinds"].clone())?;
        if blinds.small.status == "CURRENT" {
            game.blind = Some(Blind::Small);
        } else if blinds.big.status == "CURRENT" {
            game.blind = Some(Blind::Big);
        } else if blinds.boss.status == "CURRENT" {
            game.blind = Some(Blind::Boss);
        } else {
            game.blind = None;
        }

        game.stage = match serde_json::from_value::<String>(raw["state"].clone())?.as_str() {
            "BLIND_SELECT" => Stage::PreBlind(),
            "SELECTING_HAND" => Stage::Blind(game.blind.unwrap()),
            "SHOP" => Stage::Shop(),
            "SMODS_BOOSTER_OPENED" => Stage::PackOpen(), // TODO: Actully get what the contents of the pack is
            s => {
                return Err(format!("Unknown stage: {}", s).into());
            }
        };

        // Get hand levels, times played, and chips + mult from balatrobot
        let raw_planetarium: RawPlanetarium = serde_json::from_value(raw["hands"].clone())?;
        game.planetarium = Planetarium::try_from(raw_planetarium)?;

        let consumables_raw: Vec<RawItem> =
            serde_json::from_value(raw["consumables"]["cards"].clone())?;

        consumables_raw
            .into_iter()
            .for_each(|consumable| match Consumable::try_from(consumable) {
                Ok(c) => game.consumables.push(c),
                Err(e) => warn!("{}", e),
            });

        let jokers_raw: Vec<RawItem> = serde_json::from_value(raw["jokers"]["cards"].clone())?;
        jokers_raw
            .into_iter()
            .for_each(|joker| match Jokers::try_from(joker) {
                Ok(j) => game.jokers.push(j),
                Err(e) => warn!("{}", e),
            });

        // game.reward =
        //
        //
        if let Some(raw_packs) = raw.get("packs")
            && let Some(raw_shop) = raw.get("shop")
        {
            let mut jokers: Vec<Jokers> = Vec::new();
            let mut consumables: Vec<Consumable> = Vec::new();
            let mut packs: Vec<Pack> = Vec::new();

            // for item in serde_json::from_value(raw_shop["cards"])

            serde_json::from_value::<Vec<RawItem>>(raw_shop["cards"].clone())?
                .into_iter()
                .for_each(|item: RawItem| match item.set.as_str() {
                    "JOKER" => match Jokers::try_from(item) {
                        Ok(j) => jokers.push(j),
                        Err(e) => warn!("{}", e),
                    },
                    "PLANET" | "TAROT" => match Consumable::try_from(item) {
                        Ok(c) => consumables.push(c),
                        Err(e) => warn!("{}", e),
                    },
                    s => {
                        warn!("Unknown set: {}", s);
                    }
                });

            serde_json::from_value::<Vec<RawItem>>(raw_packs["cards"].clone())?
                .into_iter()
                .for_each(|item: RawItem| match Pack::try_from(item) {
                    Ok(p) => packs.push(p),
                    Err(e) => warn!("{}", e),
                });

            game.shop.jokers = jokers;
            game.shop.consumables = consumables;
            game.shop.packs = packs;
        }

        if let Some(hand) = raw.get("hand") {
            let mut cards: Vec<(Card, bool)> = Vec::new();

            serde_json::from_value::<Vec<RawItem>>(hand["cards"].clone())?
                .into_iter()
                .for_each(|item| {
                    let highlight = item.state.highlight;
                    match Card::try_from(item) {
                        Ok(c) => cards.push((c, highlight)),
                        Err(e) => warn!("Failed parse card: {}", e),
                    }
                });

            let available = RawAvailable {
                cards: cards.clone(),
            };

            let available_json = serde_json::to_value(available)?;
            game.available = serde_json::from_value(available_json)?; // TODO: Scuffed but should work

            game.held = cards.into_iter().map(|(c, _)| c).collect();
        }

        if let Some(discards) = raw.get("discard") {
            let mut cards: Vec<Card> = Vec::new();

            serde_json::from_value::<Vec<RawItem>>(discards["cards"].clone())?
                .into_iter()
                .for_each(|item| match Card::try_from(item) {
                    Ok(c) => cards.push(c),
                    Err(e) => warn!("Failed to parse card: {}", e),
                });

            game.discarded = cards;
        }

        // Get deck
        let mut cards: Vec<Card> = Vec::new();
        let deck = raw["cards"]["cards"].clone();

        serde_json::from_value::<Vec<RawItem>>(deck)?
            .into_iter()
            .for_each(|item| match Card::try_from(item) {
                Ok(c) => cards.push(c),
                Err(e) => warn!("Error parsing card: {}", e),
            });

        let deck_raw = RawDeck { cards };
        let deck_json = serde_json::to_value(deck_raw)?;
        game.deck = serde_json::from_value(deck_json)?; // Again a little scuffed but ok

        return Ok(game);
    }
}
