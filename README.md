# autopose

An offline search for hand grasp poses. For an object's mesh it searches for a pose in which the hand holds the object with firm contact, and hands the result to Offset Maker as a draft grip for ROCK, a Fallout 4 VR mod.

**A personal tool.** The author will not release it on Nexus Mods, so do not expect it there: what is in this repository is all that is provided, with no packaged release and no support, and you use it at your own risk.

## What is here

| Path | Contents |
| --- | --- |
| `autopose` | The search: hand rig, grasp model, CMA-ES optimizer, catalog, export and the link to the running editor |
| `autopose/gpu`, `docker` | The GPU version of the search and the container it runs in |
| `specs` | Hand-written grasp specifications, one per mesh, named by its representative form ID |
| `tools` | Scripts that harvest the catalog and write specifications |
| `tests` | Tests |

It works on Offset Maker's prepared assets and needs that tool's checkout. No game files are in this repository.

## Running

```text
python -m autopose.run search 0001F90A --hands right left
python -m autopose.run search --all --hands right left
python -m autopose.run push 0001F90A --hands left
```

`search` keeps the best restart for each mesh and hand and skips results that already exist, so an interrupted run resumes. `push` sends a result to Offset Maker, which must be running.

## License

[Personal Mod License](LICENSE). You may reuse its code in your own mods and tools; you may not release it or bundle it into your own mod, mod list or pack without the author's explicit permission.
