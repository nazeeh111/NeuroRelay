# Public inputs and terms

Only manifest metadata is tracked. The DANDI downloads are open-access
macaque recordings under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Each Dandiset describes one animal. Split suffixes do not designate new animals.
The pinned [manifest](../study/assets.json) contains byte sizes, archive IDs,
SHA-256 digests and DataLad mirror revisions. Verify all bytes before decoding.

- Rouse and Schieber, [FALCON M1-A](https://dandiarchive.org/dandiset/000941/draft),
  reach-to-grasp EMG. One macaque L.
- Rouse and Schieber, [FALCON M1-B](https://dandiarchive.org/dandiset/001209/draft),
  additional reach-to-grasp recordings. One macaque X.
- Nason-Tomaszewski, Mender and Chestek, [FALCON M2](https://dandiarchive.org/dandiset/000953/draft),
  two finger group velocities. One macaque N.

The upstream [FALCON implementation](https://github.com/snel-repo/falcon-challenge/tree/770c9b9597b8f58bf67b5a9ec6401ef705a2cb0f)
is MIT licensed. The project installs it separately. The native check uses
its NWB binning, decoder interface, evaluator and scorer. It never submits to
EvalAI. Public minival is a subset of calibration and cannot be scored as a
fresh session. No human recording or hidden test labels are requested.
