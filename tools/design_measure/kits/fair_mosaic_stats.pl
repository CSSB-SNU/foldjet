#!/usr/bin/perl
# k6fair: medians / spread of ~/kit-results/fair_k6/mosaic.jsonl (no python on the login node). job 103250 = first smoke (with refold) is excluded.
use JSON::PP; use strict;
sub med { my @a=sort{$a<=>$b}@_; return @a? ($#a%2? ($a[$#a/2-.5]+$a[$#a/2+.5])/2 : $a[$#a/2]) : "nan" }
my (%k,%f);
open my $h,"<","$ENV{HOME}/kit-results/fair_k6/mosaic.jsonl"; while(<$h>){ s/NaN/null/g; my $d=decode_json($_); next if ($d->{job}//"") eq "103250" || $d->{rc};
  if($d->{arm} eq "kit"){ push @{$k{$d->{mode}}{s}}, ($d->{s1}, $d->{s2}); push @{$k{$d->{mode}}{u}}, $d->{steady_util}; push @{$k{$d->{mode}}{w}}, $d->{whole_util}; }
  else { my @p=@{$d->{per_design_s_per_step}}; shift @p; my $key="$d->{act}_rc$d->{recycles}"; push @{$f{$key}{s}}, @p; push @{$f{$key}{u}}, $d->{steady_util}; push @{$f{$key}{w}}, $d->{whole_util}; push @{$f{$key}{reps}},1; } }
for my $m (sort keys %k){ my @s=sort{$a<=>$b}@{$k{$m}{s}}; printf "kit %-6s reps=%d med=%.4f min=%.4f max=%.4f steady_util=%.1f whole=%.1f\n",$m,@s/2,med(@s),$s[0],$s[-1],med(@{$k{$m}{u}}),med(@{$k{$m}{w}}); }
for my $m (sort keys %f){ my @s=sort{$a<=>$b}@{$f{$m}{s}}; printf "fj  %-10s reps=%d med=%.4f min=%.4f max=%.4f steady_util=%.1f whole=%.1f (designs 2..3 of each process)\n",$m,scalar@{$f{$m}{reps}},med(@s),$s[0],$s[-1],med(@{$f{$m}{u}}),med(@{$f{$m}{w}}); }
