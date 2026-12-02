use postflop_core::{rules::Phase, GameSpec};
use serde_json::{json, Value};

fn fixtures() -> Value {
    serde_json::from_str(include_str!("../../data/postflop/reference-v1.json")).unwrap()
}
fn game() -> Value {
    fixtures()["fixtures"][0]["game"].clone()
}
fn run(g: Value, events: Value, showdown: Value) -> Value {
    serde_json::from_str(&postflop_core::request_json(
        &json!({"schemaVersion":1,"op":"replay","game":g,"events":events,"showdown":showdown})
            .to_string(),
    ))
    .unwrap()
}
fn inspect(g: Value) -> Value {
    run(g, json!([]), Value::Null)
}

#[test]
fn frozen_m0_rules_and_payoff_fixtures_match() {
    for f in fixtures()["fixtures"].as_array().unwrap() {
        let r = run(
            f["game"].clone(),
            f["events"].clone(),
            f.get("showdown").cloned().unwrap_or(Value::Null),
        );
        assert_eq!(r["ok"], true, "{}: {r}", f["id"]);
        let result = &r["result"];
        assert_eq!(result["state"]["phase"], f["expected"]["phase"]);
        assert_eq!(result["state"]["stacks"], f["expected"]["stacks"]);
        let total = result["state"]["potBeforeStreet"].as_u64().unwrap()
            + result["state"]["streetBets"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .sum::<u64>();
        assert_eq!(total, f["expected"]["pot"].as_u64().unwrap());
        assert_eq!(
            result["settlement"]["stacks"],
            f["expected"]["settledStacks"]
        );
        assert_eq!(result["settlement"]["netChips"], f["expected"]["netChips"]);
        assert_eq!(result["policyAvailable"], false);
        assert_eq!(result["memory"]["allocationAuthorized"], false);
    }
}

#[test]
fn invalid_inputs_fail_without_fallback() {
    let mut variants = vec![];
    for (field, value) in [
        ("schemaVersion", json!(2)),
        ("unitsPerBb", json!(0)),
        ("toAct", json!(2)),
        ("potBeforeStreet", json!(0)),
        ("lastFullRaise", json!(0)),
        ("board", json!([0, 0, 1])),
        ("stacks", json!([9_007_199_254_740_991u64, 1])),
    ] {
        let mut g = game();
        g[field] = value;
        variants.push(g);
    }
    let mut g = game();
    g["ranges"][0] = json!([]);
    variants.push(g);
    let mut g = game();
    g["ranges"][1] = g["ranges"][0].clone();
    variants.push(g);
    let mut g = game();
    g["ranges"][0][0]["weight"] = json!(-1);
    variants.push(g);
    let mut g = game();
    g["ranges"][0][0]["comboKey"] = json!(1326);
    variants.push(g);
    let mut g = game();
    g["ranges"][0] = json!([g["ranges"][0][0].clone(), g["ranges"][0][0].clone()]);
    variants.push(g);
    let mut g = game();
    g["payoff"] = json!({"kind":"raked","rate":0.05});
    variants.push(g);
    let mut g = game();
    g["betting"]["minBet"] = json!(0);
    variants.push(g);
    let mut g = game();
    g["acted"] = json!([true, true]);
    variants.push(g);
    let mut g = game();
    g["stacks"] = json!([0, 100]);
    variants.push(g);
    let mut g = game();
    g["surprise"] = json!(true);
    variants.push(g);
    for g in variants {
        let r = inspect(g);
        assert_eq!(r["ok"], false, "{r}");
        assert!(r.get("result").is_none());
    }
    let r: Value =
        serde_json::from_str(&postflop_core::request_json("{\"schemaVersion\":NaN}")).unwrap();
    assert_eq!(r["ok"], false);
    assert!(postflop_core::request_json(&" ".repeat(1_048_577)).contains("request-size"));
}

#[test]
fn equivalent_ordering_and_zero_or_blocked_entries_have_one_key() {
    let mut a = game();
    a["ranges"][0] = json!([{"comboKey":1323,"weight":2},{"comboKey":1273,"weight":1}]);
    let mut b = a.clone();
    b["ranges"][0] = json!([{"comboKey":1273,"weight":0.5},{"comboKey":1323,"weight":1},{"comboKey":1,"weight":100},{"comboKey":5,"weight":0}]);
    b["board"] = json!([10, 0, 5, 15, 20]);
    for s in b["betting"]["streets"].as_array_mut().unwrap() {
        s["bets"][0].as_array_mut().unwrap().reverse();
    }
    let (a, b) = (inspect(a), inspect(b));
    assert_eq!(a["ok"], true, "{a}");
    assert_eq!(b["ok"], true, "{b}");
    assert_eq!(a["result"]["gameKey"], b["result"]["gameKey"]);
    let mut c = game();
    c["board"] = json!([0, 5, 10, 20, 15]);
    assert_ne!(
        inspect(game())["result"]["gameKey"],
        inspect(c)["result"]["gameKey"]
    );
}

#[test]
fn rounding_effective_caps_minimums_and_off_tree_actions_are_explicit() {
    let mut g = game();
    g["potBeforeStreet"] = json!(10001);
    assert_eq!(inspect(g)["result"]["actions"][1]["target"], 5001);
    let mut g = game();
    g["stacks"] = json!([3000, 1000]);
    assert_eq!(
        inspect(g)["result"]["actions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["check", "wager:1000"]
    );
    let mut g = game();
    g["betting"]["streets"][2]["bets"][0] = json!([{"kind":"to","chips":500}]);
    assert_eq!(inspect(g)["result"]["actions"].as_array().unwrap().len(), 2); // check + explicit all-in
    assert_eq!(
        run(
            game(),
            json!([{"kind":"action","id":"wager:4999"}]),
            Value::Null
        )["ok"],
        false
    );
    assert_eq!(
        run(game(), json!([{"kind":"card","card":3}]), Value::Null)["ok"],
        false
    );

    // Checking before a short effective wager leaves acted=true. The covering
    // bettor still has chips, but this generated state must also be a valid root.
    let mut g = game();
    g["stacks"] = json!([1000, 10000]);
    g["betting"]["minBet"] = json!(2000);
    g["lastFullRaise"] = json!(2000);
    let next = run(
        g.clone(),
        json!([
            {"kind":"action","id":"check"},
            {"kind":"action","id":"wager:1000"}
        ]),
        Value::Null,
    );
    assert_eq!(next["ok"], true, "{next}");
    for field in [
        "board",
        "potBeforeStreet",
        "stacks",
        "streetBets",
        "toAct",
        "acted",
        "lastFullRaise",
        "raises",
    ] {
        g[field] = next["result"]["state"][field].clone();
    }
    let root = inspect(g);
    assert_eq!(root["ok"], true, "{root}");
    assert_eq!(root["result"]["actions"], next["result"]["actions"]);
}

#[test]
fn repeated_raises_and_short_calls_conserve_all_chips() {
    let mut g = game();
    g["stacks"] = json!([195000, 195000]);
    g["betting"]["maxRaises"] = json!(2);
    let game: GameSpec = serde_json::from_value(g).unwrap();
    let game = game.validate().unwrap();
    let mut s = game.root();
    for id in ["wager:5000", "wager:25000", "wager:85000"] {
        s = s.play(id, &game.spec.betting).unwrap();
        assert_eq!(s.total_chips(), 400000);
    }
    assert_eq!(s.raises, 2);
    assert!(s
        .actions(&game.spec.betting)
        .iter()
        .all(|a| a.target.is_none()));
    assert!(s.play("wager:195000", &game.spec.betting).is_err());
    let mut g = super_game();
    g["stacks"] = json!([0, 3000]);
    g["streetBets"] = json!([10000, 0]);
    g["toAct"] = json!(1);
    g["acted"] = json!([true, false]);
    g["lastFullRaise"] = json!(10000);
    let r = run(
        g,
        json!([{"kind":"action","id":"call"}]),
        json!([[48, 51], [44, 47]]),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["result"]["state"]["stacks"], json!([7000, 0]));
    assert_eq!(r["result"]["settlement"]["stacks"], json!([23000, 0]));
}
fn super_game() -> Value {
    fixtures()["fixtures"][0]["game"].clone()
}

#[test]
fn allin_runouts_no_private_leak_and_invalid_showdowns() {
    let mut blocked = game();
    blocked["board"] = json!([0, 5, 10]);
    assert_eq!(
        run(
            blocked,
            json!([{"kind":"action","id":"check"},{"kind":"action","id":"check"},{"kind":"card","card":48}]),
            Value::Null
        )["ok"],
        false
    );
    let mut g = game();
    g["board"] = json!([0, 5, 10]);
    g["stacks"] = json!([1000, 1000]);
    let events = json!([{"kind":"action","id":"wager:1000"},{"kind":"action","id":"call"},{"kind":"card","card":15},{"kind":"card","card":20}]);
    let r = run(g.clone(), events.clone(), json!([[48, 51], [44, 47]]));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["result"]["settlement"]["stacks"], json!([12000, 0]));
    assert_eq!(run(g, events, json!([[48, 51], [48, 51]]))["ok"], false);
    assert_eq!(
        run(game(), json!([]), json!([[48, 51], [44, 47]]))["ok"],
        false
    );
    let r = run(
        game(),
        json!([{"kind":"action","id":"check"},{"kind":"action","id":"check"}]),
        Value::Null,
    );
    assert!(r["result"]["settlement"].is_null());
    let r = run(
        game(),
        json!([{"kind":"action","id":"wager:5000"},{"kind":"action","id":"fold"},{"kind":"action","id":"check"}]),
        Value::Null,
    );
    assert_eq!(r["ok"], false);
}

#[test]
fn full_ranges_are_supported_and_preflight_never_allocates_dense_equity() {
    let mut g = game();
    g["board"] = json!([0, 5, 10]);
    let all: Vec<_> = postflop_core::cards::all_combos()
        .iter()
        .map(|c| json!({"comboKey":c.key(),"weight":1}))
        .collect();
    g["ranges"] = json!([all, all]);
    let r = inspect(g);
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(
        r["result"]["canonicalGame"]["ranges"][0]
            .as_array()
            .unwrap()
            .len(),
        1176
    );
    assert!(r["result"]["compatibleMass"].as_f64().unwrap() > 0.9);
    assert_eq!(r["result"]["memory"]["allocationAuthorized"], false);
    assert_eq!(r["result"]["memory"]["complete"], true);
    assert!(
        r["result"]["memory"]["estimatedPeakBytes"]
            .as_u64()
            .unwrap()
            > 2_000_000_000
    );
}

#[test]
fn every_river_branch_preserves_chips_and_only_legal_chance_is_accepted() {
    let game: GameSpec = serde_json::from_value(game()).unwrap();
    let game = game.validate().unwrap();
    fn walk(g: &postflop_core::ValidatedGame, s: postflop_core::rules::State) -> usize {
        assert_eq!(s.total_chips(), 100000);
        if s.phase != Phase::Decision {
            return 1;
        }
        let mut root = g.spec.clone();
        root.board = s.board.clone();
        root.pot_before_street = s.pot_before_street;
        root.stacks = s.stacks;
        root.street_bets = s.street_bets;
        root.to_act = s.to_act.unwrap();
        root.acted = s.acted;
        root.last_full_raise = s.last_full_raise;
        root.raises = s.raises;
        root.validate()
            .expect("every generated decision must be a valid independent root");
        let actions = s.actions(&g.spec.betting);
        assert!(!actions.is_empty());
        actions
            .into_iter()
            .map(|a| walk(g, s.play(&a.id, &g.spec.betting).unwrap()))
            .sum()
    }
    assert!(walk(&game, game.root()) > 10);
    let mut g = super_game();
    g["board"] = json!([0, 5, 10, 15]);
    let g: GameSpec = serde_json::from_value(g).unwrap();
    let g = g.validate().unwrap();
    let s = g
        .root()
        .play("check", &g.spec.betting)
        .unwrap()
        .play("check", &g.spec.betting)
        .unwrap();
    for card in 0..52u8 {
        assert_eq!(
            s.deal(card, &g.spec.betting).is_ok(),
            !s.board.contains(&card)
        );
    }
}

#[test]
fn ties_pay_the_odd_chip_to_oop_and_impossible_root_histories_fail() {
    let mut g = game();
    g["board"] = json!([32, 36, 40, 44, 48]);
    g["potBeforeStreet"] = json!(10001);
    g["ranges"] = json!([[{"comboKey":0,"weight":1}],[{"comboKey":8,"weight":1}]]);
    let r = run(
        g,
        json!([{"kind":"action","id":"check"},{"kind":"action","id":"check"}]),
        json!([[1, 0], [4, 2]]),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["result"]["settlement"]["netChips"], json!([5001, 5000]));
    let mut g = game();
    g["streetBets"] = json!([1000, 1000]);
    assert_eq!(inspect(g)["ok"], false);
    let mut g = game();
    g["raises"] = json!(1);
    assert_eq!(inspect(g)["ok"], false);
    let mut g = game();
    g["streetBets"] = json!([2000, 0]);
    g["toAct"] = json!(1);
    g["acted"] = json!([true, false]);
    // An opening 2bb bet establishes a 2bb full increment, not 1bb.
    assert_eq!(inspect(g)["ok"], false);
    let mut g = game();
    g["streetBets"] = json!([1000, 4000]);
    g["acted"] = json!([false, true]);
    g["raises"] = json!(1);
    g["lastFullRaise"] = json!(2000);
    assert_eq!(inspect(g)["ok"], false);
    let mut g = game();
    g["toAct"] = json!(1);
    assert_eq!(inspect(g)["ok"], false);
    let mut g = fixtures()["fixtures"][5]["game"].clone();
    g["acted"] = json!([true, true]);
    assert_eq!(inspect(g)["ok"], false);
    let mut g = game();
    g["ranges"][0] = json!([{"comboKey":1323,"weight":1e308},{"comboKey":1273,"weight":1e-308}]);
    assert_eq!(inspect(g)["error"]["code"], "range-underflow");
    let mut g = game();
    g["ranges"] = json!([[{"comboKey":1323,"weight":1},{"comboKey":1125,"weight":1e-200}],
        [{"comboKey":1321,"weight":1},{"comboKey":1274,"weight":1e-200}]]);
    assert_eq!(inspect(g)["error"]["code"], "range-underflow");
}

#[test]
fn an_incomplete_census_never_claims_the_tree_fits() {
    let mut g = game();
    g["stacks"] = json!([1_000_000_000u64, 1_000_000_000u64]);
    g["betting"]["maxRaises"] = Value::Null;
    g["betting"]["minBet"] = json!(1);
    g["lastFullRaise"] = json!(1);
    g["betting"]["streets"][2]["bets"] =
        json!([[{"kind":"to","chips":1}],[{"kind":"to","chips":1}]]);
    g["betting"]["streets"][2]["raises"] =
        json!([[{"kind":"pot","basisPoints":1}],[{"kind":"pot","basisPoints":1}]]);
    let r = inspect(g);
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["result"]["memory"]["complete"], false);
    assert!(r["result"]["memory"]["estimatedPeakBytes"].is_null());
    assert!(r["result"]["memory"]["exceedsSoftGoal"].is_null());
}
