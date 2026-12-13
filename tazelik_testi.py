"""
Tazelik testi: etiketli kırpımlarda (tazelik_kirpimlari/) bizim tazelik kararımızı ölçer.
Arayüzdeki "Eğittiğimiz model" seçeneğiyle aynı fonksiyon kullanılır (birlestir_hepsi.yerel_tazelik).

Çalıştır: python tazelik_testi.py
Çıktı   : ürün başına doğru sayıları + yanlış bilinen kırpımların listesi.
          'orta' etiketli kırpımlar ayrı sayılır (taze/çürük arası, kesin doğru cevabı yok).
"""
import csv
import os
from collections import defaultdict

import cv2

from birlestir_hepsi import tazelik_oturumlari, yerel_tazelik

KLASOR = os.path.dirname(os.path.abspath(__file__))
KIRPIMLAR = os.path.join(KLASOR, 'tazelik_kirpimlari')


def main():
    oturumlar = tazelik_oturumlari()
    with open(os.path.join(KIRPIMLAR, 'etiketler.csv'), encoding='utf-8') as f:
        satirlar = list(csv.DictReader(f))

    sayac = defaultdict(lambda: defaultdict(int))
    yanlislar = []
    for s in satirlar:
        goruntu = cv2.imread(os.path.join(KIRPIMLAR, s['dosya']))
        if goruntu is None:
            print('okunamadı:', s['dosya'])
            continue
        karar, guven = yerel_tazelik(oturumlar, goruntu, s['urun'])
        karar = karar or 'belirsiz'
        etiket, urun = s['etiket'], s['urun']
        c = sayac[urun]
        c[etiket + '_toplam'] += 1
        if etiket == 'taze':
            c['taze_dogru'] += karar == 'taze'
            c['taze_yanlis_curuk'] += karar == 'curuk'
        elif etiket == 'curuk':
            c['curuk_yakalandi'] += karar == 'curuk'
            c['curuk_kacti'] += karar == 'taze'
        if etiket in ('taze', 'curuk') and karar != etiket:
            yanlislar.append((s['dosya'], urun, etiket, karar, guven))

    print(f"\n{'ürün':10s} {'taze doğru':>12s} {'taze->çürük':>12s} {'çürük yakalandı':>16s} {'çürük->taze':>12s}")
    top = defaultdict(int)
    for urun, c in sorted(sayac.items()):
        print(f"{urun:10s} {c['taze_dogru']:>5d}/{c['taze_toplam']:<6d} {c['taze_yanlis_curuk']:>12d} "
              f"{c['curuk_yakalandi']:>9d}/{c['curuk_toplam']:<6d} {c['curuk_kacti']:>12d}")
        for k, v in c.items():
            top[k] += v
    print(f"{'TOPLAM':10s} {top['taze_dogru']:>5d}/{top['taze_toplam']:<6d} {top['taze_yanlis_curuk']:>12d} "
          f"{top['curuk_yakalandi']:>9d}/{top['curuk_toplam']:<6d} {top['curuk_kacti']:>12d}")
    print('\n(geri kalanlar "orta" ya da "emin değilim" denenler)')

    if yanlislar:
        print('\nYanlış bilinenler:')
        for dosya, urun, etiket, karar, guven in yanlislar:
            g = f'{guven:.2f}' if guven is not None else '-'
            print(f'  {dosya:40s} {urun:9s} etiket={etiket:6s} karar={karar:8s} güven={g}')


if __name__ == '__main__':
    main()
