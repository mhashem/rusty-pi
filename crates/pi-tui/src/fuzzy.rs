//! Fuzzy matching for pickers.

/// Scores how well `query` matches, higher being better. `None` when a letter is missing. Every
/// word of the query must match somewhere.
pub fn fuzzy_score(query: &str, text: &str) -> Option<i32> {
    let text: Vec<char> = text.to_lowercase().chars().collect();
    query.to_lowercase().split_whitespace().map(|word| score_word(word, &text)).sum()
}

fn score_word(word: &str, text: &[char]) -> Option<i32> {
    let word: Vec<char> = word.chars().collect();
    if let Some(position) = text.windows(word.len()).position(|window| window == word) {
        let at_word_start = position == 0 || !text[position - 1].is_alphanumeric();
        let exact = text.len() == word.len();
        return Some(
            1000 + 200 * i32::from(at_word_start) + 500 * i32::from(exact) - position.min(100) as i32,
        );
    }
    let mut score = 0;
    let mut position = 0;
    let mut previous = None;
    for letter in word {
        let found = position + text[position..].iter().position(|&c| c == letter)?;
        score += match previous {
            Some(last) if found == last + 1 => 15,
            _ if found == 0 || !text[found - 1].is_alphanumeric() => 10,
            _ => -((found - position).min(10) as i32),
        };
        previous = Some(found);
        position = found + 1;
    }
    Some(score)
}

/// Matching items, best first. Equal scores and an empty query keep the original order.
pub fn fuzzy_filter<'a, T>(query: &str, items: &'a [T], text: impl Fn(&T) -> String) -> Vec<&'a T> {
    let mut scored: Vec<(i32, &T)> =
        items.iter().filter_map(|item| Some((fuzzy_score(query, &text(item))?, item))).collect();
    scored.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    scored.into_iter().map(|(_, item)| item).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_whole_matches() {
        let models = ["openai/gpt-6-mini", "anthropic/claude-opus-5", "anthropic/claude-sonnet-5"];
        let best = |query| fuzzy_filter(query, &models, |model| model.to_string()).first().copied().copied();
        assert_eq!(best("sonnet"), Some(models[2]));
        assert_eq!(best("cl op"), Some(models[1]));
        assert_eq!(best("gpmn"), Some(models[0]));
        assert_eq!(best("xyz"), None);
        assert_eq!(best(""), Some(models[0]));
    }
}
