python benchmark.py --warmup 0 --seed 75 --dims -1 --rep 1 --dist wikitext --csv wikitext.csv --algos SchattenxMuon+ Muon+ AOLxMuon+ --iters 1 2 3 4 5 6 7 8 9 10 13 15
python plot.py wikitext

python benchmark.py --warmup 0 --seed 75 --dims 512 --rep 1 --csv normal.csv --algos SchattenxMuon+ Muon+ AOLxMuon+ --iters 1 2 3 4 5 6 7 8 9 10 13 15
python plot.py normal

