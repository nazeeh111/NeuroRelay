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

## Independent reaching archive

The independent source is Perich, Miller, Azabou and Dyer (2025),
[Long-term recordings of motor and premotor cortical spiking activity during
reaching in monkeys](https://doi.org/10.48324/dandi.000688/0.250122.1735),
DANDI 000688 version 0.250122.1735, CC BY 4.0. The DANDI prose mentions both
three and four subjects. The [published snapshot](https://github.com/dandisets/000688/tree/0.250122.1735)
has four subjects and 111 distinct NWB objects. Use the release tag for
the count, identifiers and license. The draft includes a placeholder DOI
and a stale count in its metadata. The [release manifest](../study/reaching.json)
has no observations. Group records by animal and task before sorting dates.
