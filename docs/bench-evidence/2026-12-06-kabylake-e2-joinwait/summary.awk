BEGIN{FS=","}
FNR==1{split(FILENAME,a,"_"); w=a[3]; sub(/\.csv/,"",w)}
/^#/||$1=="Row"{next}
{st=$11" "$3; k=$1" "$2"|"st; key=k"|"$5"|"w; s[key]+=$6; c[key]++; cells[k]=st; states[st]=1}
function m(k,sc,w){return s[k"|"sc"|"w]/c[k"|"sc"|"w]}
END{
 for(k in cells){st=cells[k];
  # cell best over all schedules and both waits
  split("vec guided guided/F25r guidedJ guidedJ/F25r guidedJ/F50r",L," "); b=1e9
  for(i=1;i<=6;i++) for(j=0;j<2;j++){w=(j?"cv":"yield"); v=m(k,L[i],w); if(v<b)b=v}
  for(i=1;i<=6;i++) for(j=0;j<2;j++){w=(j?"cv":"yield"); r=m(k,L[i],w)/b; g[st"|"L[i]"|"w]+=log(r); n[st"|"L[i]"|"w]++; if(r>wr[st"|"L[i]"|"w])wr[st"|"L[i]"|"w]=r}
  for(i=4;i<=6;i++){q=m(k,L[i],"cv")/m(k,L[i],"yield"); cy[st"|"L[i]]=cy[st"|"L[i]]" "sprintf("%.2f",q); if(!(st"|"L[i] in lo)||q<lo[st"|"L[i]])lo[st"|"L[i]]=q; if(q>hi[st"|"L[i]])hi[st"|"L[i]]=q}
 }
 for(st in states){print "== "st; for(i=1;i<=6;i++) for(j=0;j<2;j++){w=(j?"cv":"yield"); kk=st"|"L[i]"|"w; printf "  %-14s %-5s %.3f (%.2f)\n", L[i], w, exp(g[kk]/n[kk]), wr[kk]}
  for(i=4;i<=6;i++) printf "  cv/yield %s: %.2f-%.2f\n", L[i], lo[st"|"L[i]], hi[st"|"L[i]]}
}
