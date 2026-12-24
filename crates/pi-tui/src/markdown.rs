//! Markdown as terminal lines.

use pulldown_cmark::{Alignment, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

use crate::text::{paint, visible_width, wrap};

/// ANSI styles such as `"1;36"` for each kind of text.
#[derive(Debug, Clone, Default)]
pub struct MarkdownStyle {
    /// Everything that has no style of its own.
    pub base: String,
    pub heading: String,
    pub code: String,
    pub code_block: String,
    pub quote: String,
    pub link: String,
    pub dim: String,
}

/// Renders for a given width. Text that is still arriving renders fine: unclosed blocks run to the
/// end.
pub fn render_markdown(source: &str, width: usize, style: &MarkdownStyle) -> Vec<String> {
    let mut renderer = Renderer { style, width: width.max(10), ..Renderer::new(style) };
    let options = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    for event in Parser::new_ext(source, options) {
        renderer.event(event);
    }
    renderer.flush();
    while renderer.lines.last().is_some_and(|line| line.trim().is_empty()) {
        renderer.lines.pop();
    }
    renderer.lines
}

struct Table {
    alignments: Vec<Alignment>,
    rows: Vec<Vec<String>>,
}

struct Renderer<'a> {
    style: &'a MarkdownStyle,
    width: usize,
    lines: Vec<String>,
    /// Styled text of the current paragraph, cell or heading.
    inline: String,
    /// Active inline styles, outermost first.
    styles: Vec<String>,
    /// Prefixes of the surrounding quotes and lists.
    indents: Vec<String>,
    /// Bullet for the next line only.
    bullet: Option<String>,
    /// Next number per open list; `None` for bullets.
    lists: Vec<Option<u64>>,
    code: Option<String>,
    link: Option<String>,
    table: Option<Table>,
}

impl<'a> Renderer<'a> {
    fn new(style: &'a MarkdownStyle) -> Self {
        Self {
            style,
            width: 80,
            lines: Vec::new(),
            inline: String::new(),
            styles: vec![style.base.clone()],
            indents: Vec::new(),
            bullet: None,
            lists: Vec::new(),
            code: None,
            link: None,
            table: None,
        }
    }

    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => match &mut self.code {
                Some(code) => code.push_str(&text),
                None => self.text(&text),
            },
            Event::Code(text) => {
                let code = self.style.code.clone();
                self.styled(&code, &text);
            }
            // Tags in prose are shown as they are, since models write them on purpose.
            Event::Html(text) | Event::InlineHtml(text) => self.text(&text),
            Event::SoftBreak => self.inline.push(' '),
            Event::HardBreak => self.inline.push('\n'),
            Event::Rule => {
                self.gap();
                let rule = paint(&self.style.dim, &"─".repeat(self.inner_width().min(80)));
                self.push_line(rule);
                self.gap();
            }
            Event::TaskListMarker(done) => self.text(if done { "[x] " } else { "[ ] " }),
            _ => {}
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph if self.lists.is_empty() => self.gap(),
            Tag::Heading { level, .. } => {
                self.gap();
                self.styles.push(self.style.heading.clone());
                if level as usize > 2 {
                    self.text(&format!("{} ", "#".repeat(level as usize)));
                }
            }
            Tag::BlockQuote(_) => {
                self.flush();
                self.gap();
                self.indents.push(paint(&self.style.dim, "│ "));
                self.styles.push(self.style.quote.clone());
            }
            Tag::CodeBlock(kind) => {
                self.flush();
                self.gap();
                let language = match &kind {
                    CodeBlockKind::Fenced(language) => language.split_whitespace().next().unwrap_or(""),
                    CodeBlockKind::Indented => "",
                };
                let fence = paint(&self.style.dim, &format!("```{language}"));
                self.push_line(fence);
                self.code = Some(String::new());
            }
            Tag::List(first) => {
                self.flush();
                if self.lists.is_empty() {
                    self.gap();
                }
                self.lists.push(first);
            }
            Tag::Item => {
                self.flush();
                let marker = match self.lists.last_mut() {
                    Some(Some(number)) => {
                        *number += 1;
                        format!("{}. ", *number - 1)
                    }
                    _ => "- ".to_owned(),
                };
                self.indents.push(" ".repeat(marker.len()));
                self.bullet = Some(paint(&self.style.link, &marker));
            }
            Tag::Emphasis => self.styles.push("3".into()),
            Tag::Strong => self.styles.push("1".into()),
            Tag::Strikethrough => self.styles.push("9".into()),
            Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. } => {
                self.link = Some(dest_url.to_string());
                self.styles.push(self.style.link.clone());
            }
            Tag::Table(alignments) => {
                self.gap();
                self.table = Some(Table { alignments, rows: Vec::new() });
            }
            Tag::TableHead | Tag::TableRow => {
                if let Some(table) = &mut self.table {
                    table.rows.push(Vec::new());
                }
            }
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => {
                self.flush();
                if self.lists.is_empty() {
                    self.gap();
                }
            }
            TagEnd::Heading(_) => {
                self.flush();
                self.styles.pop();
                self.gap();
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                while self.lines.last().is_some_and(|line| line.is_empty()) {
                    self.lines.pop();
                }
                self.indents.pop();
                self.styles.pop();
                self.gap();
            }
            TagEnd::CodeBlock => {
                for line in self.code.take().unwrap_or_default().trim_end_matches('\n').split('\n') {
                    let line = paint(&self.style.code_block, &line.replace('\t', "    "));
                    for part in wrap(&line, self.inner_width().saturating_sub(2)) {
                        self.push_line(format!("  {part}"));
                    }
                }
                let fence = paint(&self.style.dim, "```");
                self.push_line(fence);
                self.gap();
            }
            TagEnd::List(_) => {
                self.flush();
                self.lists.pop();
                if self.lists.is_empty() {
                    self.gap();
                }
            }
            TagEnd::Item => {
                self.flush();
                // An empty item still shows its bullet.
                if self.bullet.is_some() {
                    self.push_line(String::new());
                }
                self.indents.pop();
            }
            TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                self.styles.pop();
            }
            TagEnd::Link | TagEnd::Image => {
                self.styles.pop();
                if let Some(url) = self.link.take()
                    && !crate::text::strip_ansi(&self.inline).ends_with(&url)
                {
                    let dim = self.style.dim.clone();
                    self.inline.push_str(&paint(&dim, &format!(" ({url})")));
                }
            }
            TagEnd::TableCell => {
                let cell = std::mem::take(&mut self.inline);
                if let Some(row) = self.table.as_mut().and_then(|table| table.rows.last_mut()) {
                    row.push(cell);
                }
            }
            TagEnd::Table => {
                if let Some(table) = self.table.take() {
                    self.table(&table);
                }
                self.gap();
            }
            _ => {}
        }
    }

    fn text(&mut self, text: &str) {
        self.styled("", text);
    }

    fn styled(&mut self, extra: &str, text: &str) {
        let active = self.styles.iter().map(String::as_str).chain([extra]).filter(|style| !style.is_empty());
        let combined = active.collect::<Vec<_>>().join(";");
        self.inline.push_str(&paint(&combined, text));
    }

    fn inner_width(&self) -> usize {
        let used: usize = self.indents.iter().map(|indent| visible_width(indent)).sum();
        self.width.saturating_sub(used).max(10)
    }

    fn push_line(&mut self, line: String) {
        let mut prefix = self.indents.concat();
        if let Some(bullet) = self.bullet.take() {
            let outer = self.indents[..self.indents.len().saturating_sub(1)].concat();
            prefix = outer + &bullet;
        }
        self.lines.push(prefix + &line);
    }

    /// Writes the collected inline text.
    fn flush(&mut self) {
        let inline = std::mem::take(&mut self.inline);
        if !inline.trim().is_empty() {
            for line in wrap(inline.trim_end(), self.inner_width()) {
                self.push_line(line);
            }
        }
    }

    /// One blank line between blocks.
    fn gap(&mut self) {
        self.flush();
        if self.bullet.is_none() && self.lines.last().is_some_and(|line| !line.is_empty()) {
            self.lines.push(String::new());
        }
    }

    fn table(&mut self, table: &Table) {
        let columns = table.rows.iter().map(Vec::len).max().unwrap_or(0);
        if columns == 0 {
            return;
        }
        let mut widths = vec![3; columns];
        for (index, cell) in table.rows.iter().flat_map(|row| row.iter().enumerate()) {
            widths[index] = visible_width(cell).max(widths[index]);
        }
        // Too wide: take from the widest column until it fits.
        let available = self.inner_width().saturating_sub(3 * columns + 1).max(columns * 3);
        while widths.iter().sum::<usize>() > available {
            let widest = (0..columns).max_by_key(|&index| widths[index]).unwrap_or(0);
            widths[widest] -= 1;
        }
        let dim = self.style.dim.clone();
        let border = |left: &str, middle: &str, right: &str| {
            let bars: Vec<String> = widths.iter().map(|width| "─".repeat(width + 2)).collect();
            paint(&dim, &format!("{left}{}{right}", bars.join(middle)))
        };
        let bar = paint(&dim, "│");
        self.push_line(border("┌", "┬", "┐"));
        for (number, row) in table.rows.iter().enumerate() {
            let cells: Vec<Vec<String>> = (0..columns)
                .map(|index| wrap(row.get(index).map_or("", String::as_str), widths[index]))
                .collect();
            for part in 0..cells.iter().map(Vec::len).max().unwrap_or(1) {
                let mut line = bar.clone();
                for (index, cell) in cells.iter().enumerate() {
                    let text = cell.get(part).map_or("", String::as_str);
                    let space = widths[index] - visible_width(text).min(widths[index]);
                    let left = match table.alignments.get(index) {
                        Some(Alignment::Right) => space,
                        Some(Alignment::Center) => space / 2,
                        _ => 0,
                    };
                    line.push_str(&format!(" {}{text}{} {bar}", " ".repeat(left), " ".repeat(space - left)));
                }
                self.push_line(line);
            }
            if number == 0 {
                self.push_line(border("├", "┼", "┤"));
            }
        }
        self.push_line(border("└", "┴", "┘"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str, width: usize) -> Vec<String> {
        render_markdown(source, width, &MarkdownStyle::default())
    }

    fn plain(source: &str, width: usize) -> Vec<String> {
        render(source, width).iter().map(|line| crate::text::strip_ansi(line)).collect()
    }

    #[test]
    fn renders_blocks_with_single_gaps() {
        let source = "# Title\nSome *text*\nhere.\n\n- one\n- two\n  1. deep\n\n```rust\nlet x = 1;\n```\n> quoted\n\nend";
        assert_eq!(
            plain(source, 40),
            [
                "Title",
                "",
                "Some text here.",
                "",
                "- one",
                "- two",
                "  1. deep",
                "",
                "```rust",
                "  let x = 1;",
                "```",
                "",
                "│ quoted",
                "",
                "end",
            ]
        );
    }

    #[test]
    fn tables_fit_the_width() {
        let source = "| a | long column |\n|---|--:|\n| 1 | some rather long text here |";
        let lines = plain(source, 30);
        assert!(lines.iter().all(|line| visible_width(line) <= 30), "{lines:#?}");
        assert_eq!(lines[0].chars().next(), Some('┌'));
        assert!(lines[1].contains("long column │"));
    }

    #[test]
    fn every_prefix_renders_within_the_width() {
        let source = "## H `x`\n\n1. **bold _both_** [link](http://example.com/long/path)\n   - nested item with words\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\ncode that is quite long, longer than the width\n```\n<tag>\n";
        for (end, _) in source.char_indices() {
            for line in render(&source[..end], 24) {
                assert!(visible_width(&line) <= 24, "{line:?}");
            }
        }
    }
}
