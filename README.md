# okdalto.github.io

Source of Okdalto's blog about deep learning, computer graphics, and the work in between, made with Jekyll and hosted on GitHub Pages.

[Korean](https://okdalto.github.io/) · [English](https://okdalto.github.io/en/) · [About](https://okdalto.github.io/en/about/) · [RSS, Korean posts](https://okdalto.github.io/feed.xml)

## What is here

Essays, making-of notes for music videos and exhibitions, and technical tutorials on rendering and neural networks. Every post is written in Korean and translated into English; the two versions share a `ref` in their front matter, and the language button follows it.

| Path | Contents |
|---|---|
| `_posts/` | Korean posts |
| `_en/` | English translations, named after their `ref` |
| `_pages/` | About and Projects pages, and the 404 page |
| `_layouts/`, `assets/css/` | The theme |
| `_data/navigation.yml` | Menu items for each language |
| `_data/projects.yml` | The list on the Projects pages |
| `assets/` | Images and video, one folder per post |
| `CLAUDE.md` | Writing and front matter conventions, in Korean |

## Building

GitHub Pages builds the site when `master` changes. There is no Gemfile in the repository, so a local preview needs your own Jekyll setup.

Posts published before July 2026 used long Korean addresses. `jekyll-redirect-from` forwards those to the current ones, so keep the `redirect_from` lines.

## License

No license has been set for the posts, images or code. Figures with a source in their caption belong to the source named there.
