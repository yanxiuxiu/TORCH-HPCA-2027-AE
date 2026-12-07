#include <ns3/simulator.h>
#include <ns3/nstime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Tick = int64_t;
using Bytes = uint64_t;
namespace fs = std::filesystem;
struct TaskSpec {
  std::string name;
  std::vector<std::vector<int>> paths;
  std::vector<int> preloads;
  bool globalFirstRow;
};

#include "communication_config.h"
Tick Now() { return ns3::Simulator::Now().GetTimeStep(); }
void Later(Tick dt, std::function<void()> fn) {
  if (dt < 0) throw std::runtime_error("negative event delay");
  ns3::Simulator::Schedule(ns3::TimeStep(static_cast<uint64_t>(dt)), std::move(fn));
}
Tick Service(Bytes n, Bytes rate) {
  if (rate == 0) throw std::runtime_error("zero bandwidth");
  return static_cast<Tick>(std::ceil(static_cast<long double>(n) * 1.0e15L / rate));
}
double Ns(Tick t) { return static_cast<double>(t) / 1.e6; }
int Node(int x, int y) { return y * MeshWidth + x; }
int LocalNode(int local) { return Node(local % ChipWidth, local / ChipWidth); }
std::string Label(int n) {
  return "C[" + std::to_string(n % MeshWidth) + ":" + std::to_string(n / MeshWidth) + "]";
}
struct Config {
  Bytes packet=ConfigDefaults::packet, buffer=ConfigDefaults::buffer, linkRate=ConfigDefaults::linkRate;
  Bytes sramRate=ConfigDefaults::sramRate, capacity=ConfigDefaults::capacity;
  Tick hop=ConfigDefaults::hop;
  unsigned queuePackets=ConfigDefaults::queuePackets;
  void Validate() const {
    if (!packet || buffer<packet || !linkRate || !sramRate || !capacity || buffer>=capacity ||
        !queuePackets || hop<0) throw std::runtime_error("invalid packet/buffer/rate/capacity");
  }
};
struct Packet {
  int flow=0;
  Bytes size=0, offset=0;
  std::vector<int> path;
  size_t hop=0;
  Tick ready=0;
  bool transient=false, nextReserved=false;
};
using Pkt=std::shared_ptr<Packet>;
struct Flow {
  int id, src, dst;
  Bytes expected, received=0, offset=0;
  Tick firstReady=-1, firstWrite=-1, finished=-1;
  std::set<Bytes> seenOffsets;
  Flow()=default;
};
class Bench;
struct Link;
struct Sram {
  Bench* b; int id; Bytes capacity, rate, bufferBudget, dataCapacity;
  Bytes inbound=0, peakInbound=0, stored=0, peakStored=0;
  Bytes forwarding=0, peakForwarding=0, resident=0, peakResident=0, peakTotal=0;
  Bytes reads=0, writes=0; Tick busyFs=0;
  bool busy=false;
  struct Job { Bytes bytes; bool write; std::function<void()> done; };
  std::deque<Job> jobs;
  std::set<Link*> watchers;
  Sram(Bench* owner,int n,Bytes cap,Bytes bw,Bytes pool)
      : b(owner),id(n),capacity(cap),rate(bw),bufferBudget(pool),dataCapacity(cap-pool) {}
  bool Reserve(Bytes n,bool terminal);
  void ReleaseForwarding(Bytes n);
  void Receive(Pkt p,bool terminal,std::function<void()> ready);
  void Access(Bytes n,bool write,std::function<void()> done);
  void Kick();
  void AddStored(Bytes n);
  void Account();
  void Wake();
};
struct Link {
  Bench* b; int u,v; Bytes rate,capacity,used=0,peak=0,bytes=0,packets=0;
  unsigned packetLimit,reservedPackets=0;
  Tick delay,busyFs=0,waitFs=0,first=-1,last=0;
  int lastFlow=-1;
  bool busy=false;
  std::map<int,std::deque<Pkt>> queues;
  std::set<Link*> watchers;
  std::vector<std::function<void()>> injectors;
  std::vector<Tick> occupancyBins;
  Link(Bench* owner,int x,int y,Bytes bw,Tick lat,Bytes cap,unsigned limit)
      : b(owner),u(x),v(y),rate(bw),capacity(cap),packetLimit(limit),delay(lat) {}
  bool CanReserve(Bytes n) const { return reservedPackets<packetLimit && n<=capacity && used<=capacity-n; }
  bool Reserve(Bytes n);
  void Arrive(Pkt p);
  void Kick();
  void Transmit(Pkt p,Sram* dest,Link* next,bool terminal);
  void Wake();
};
class Bench {
 public:
  Config cfg;
  std::string kind,out;
  TaskSpec spec;
  Bytes amount,expectedTotal=0,receivedTotal=0;
  Tick finished=0,binWidth=10000000;
  std::map<std::pair<int,int>,std::unique_ptr<Link>> links;
  std::vector<std::unique_ptr<Sram>> srams;
  std::map<int,Flow> flows;
  std::map<int,std::vector<int>> routes;
  Bench(Config c,std::string id,Bytes n,std::string directory)
    : cfg(c),kind(std::move(id)),out(std::move(directory)),spec(Spec(kind)),amount(n) {
    cfg.Validate();
    if (!amount) throw std::runtime_error("zero tensor size");
    binWidth=std::max<Tick>(20000000,Service(amount*4,cfg.linkRate)/128);
    for (int core=0;core<CoreCount;++core) srams.emplace_back(std::make_unique<Sram>(this,core,cfg.capacity,cfg.sramRate,cfg.buffer));
    auto connect=[this](int a,int b) {
      links.emplace(std::make_pair(a,b),std::make_unique<Link>(this,a,b,cfg.linkRate,cfg.hop,cfg.queuePackets*cfg.packet,cfg.queuePackets));
      links.emplace(std::make_pair(b,a),std::make_unique<Link>(this,b,a,cfg.linkRate,cfg.hop,cfg.queuePackets*cfg.packet,cfg.queuePackets));
    };
    for (int y=0;y<MeshHeight;++y) for (int x=0;x<MeshWidth;++x) {
      if(x+1<MeshWidth)connect(Node(x,y),Node(x+1,y));
      if(y+1<MeshHeight)connect(Node(x,y),Node(x,y+1));
    }
  }
  int Map(int visual) const { return spec.globalFirstRow?Node(visual,0):LocalNode(visual); }
  Link& GetLink(int u,int v) { return *links.at({u,v}); }
  void Submit(Pkt p,std::function<void()> accepted);
  void Deliver(Pkt p);
  void AddFlow(int id,int src,int dst,Bytes n);
  void ValidateCapacity();
  void Generate(int id) {
    auto& f=flows.at(id);
    if(f.offset==f.expected)return;
    auto p=std::make_shared<Packet>();
    p->flow=id;p->offset=f.offset;p->size=std::min(cfg.packet,f.expected-f.offset);
    f.offset+=p->size;p->path=routes.at(id);
    Submit(p,[this,id]{Later(0,[this,id]{Generate(id);});});
  }
  void Run() {
    for (int v:spec.preloads)srams.at(Map(v))->AddStored(amount);
    for(size_t i=0;i<spec.paths.size();++i) {
      std::vector<int> path;
      for(int v:spec.paths[i])path.push_back(Map(v));
      AddFlow(static_cast<int>(i),path.front(),path.back(),amount);
      routes.emplace(static_cast<int>(i),std::move(path));
    }
    ValidateCapacity();
    for(size_t i=0;i<spec.paths.size();++i)Generate(static_cast<int>(i));
    Later(1000000000000000LL,[]{throw std::runtime_error("watchdog: stalled for one second");});
    ns3::Simulator::Run();
    if(receivedTotal!=expectedTotal)throw std::runtime_error("missing payload");
    for(auto& [id,f]:flows)if(f.received!=f.expected)throw std::runtime_error("flow byte mismatch");
    for(auto& s:srams) {
      s->Account();
      if(s->forwarding || s->inbound || s->resident || s->busy || !s->jobs.empty())
        throw std::runtime_error("SRAM state leaked at completion");
    }
    Output();
  }
  void Output();
};
bool Link::Reserve(Bytes n) {
  if (!CanReserve(n)) return false;
  used+=n; ++reservedPackets; peak=std::max(peak,used); return true;
}
void Link::Arrive(Pkt p) {
  p->ready=Now(); queues[p->flow].push_back(std::move(p)); Kick();
}
void Link::Wake() {
  auto ws=std::move(watchers); watchers.clear();
  for (auto* l:ws) Later(0,[l]{l->Kick();});
  auto ins=std::move(injectors); injectors.clear();
  for (auto& f:ins) Later(0,std::move(f));
}
void Link::Kick() {
  if (busy || queues.empty()) return;
  auto it=queues.upper_bound(lastFlow);
  for (size_t tried=0; tried<queues.size(); ++tried) {
    if (it==queues.end()) it=queues.begin();
    Pkt p=it->second.front();
    bool terminal=(p->hop+2 == p->path.size());
    Sram* dest=b->srams.at(p->path.at(p->hop+1)).get();
    Link* next=terminal?nullptr:&b->GetLink(p->path.at(p->hop+1),p->path.at(p->hop+2));
    // Output queues hold descriptors referencing existing SRAM allocations.
    // Their limit is not an additional physical payload buffer.
    if (next && !next->CanReserve(p->size)) {
      next->watchers.insert(this); ++it; continue;
    }
    if (!p->nextReserved && !dest->Reserve(p->size,terminal)) {
      dest->watchers.insert(this); ++it; continue;
    }
    if (next && !next->Reserve(p->size)) throw std::runtime_error("descriptor reservation changed");
    p->nextReserved=false;
    lastFlow=it->first;
    it->second.pop_front();
    if (it->second.empty()) queues.erase(it);
    busy=true;
    // Complete a packet SRAM read before serialization. No unmodeled
    // source payload copy or SRAM-to-serializer prefetch pipeline.
    if (u<CoreCount) b->srams.at(u)->Access(p->size,false,[this,p,dest,next,terminal] {
      Transmit(p,dest,next,terminal);
    });
    else Transmit(p,dest,next,terminal);
    return;
  }
}
void Link::Transmit(Pkt p,Sram* dest,Link* next,bool terminal) {
  Tick duration=Service(p->size,rate), start=Now(), end=start+duration;
  auto& f=b->flows.at(p->flow);
  if (p->hop==0 && f.firstReady<0) f.firstReady=start;
  if (first<0) first=start;
  last=end; busyFs+=duration; bytes+=p->size; ++packets; waitFs+=start-p->ready;
  for (Tick t=start;t<end;) {
    size_t ix=static_cast<size_t>(t/b->binWidth);
    if (occupancyBins.size()<=ix) occupancyBins.resize(ix+1,0);
    Tick part=std::min(end,(static_cast<Tick>(ix)+1)*b->binWidth)-t;
    occupancyBins[ix]+=part; t+=part;
  }
  bool releaseTransient=p->transient;
  Later(duration,[this,n=p->size,releaseTransient] {
    if (releaseTransient) b->srams.at(u)->ReleaseForwarding(n);
    if (!reservedPackets || used<n) throw std::runtime_error("invalid output descriptor release");
    used-=n; --reservedPackets; busy=false; Wake(); Kick();
  });
  Later(duration+delay,[p,next,dest,terminal] {
    ++p->hop;
    dest->Receive(p,terminal,[p,next] { if(next) next->Arrive(p); });
  });
}
void Sram::Account() {
  if (stored>dataCapacity || inbound>dataCapacity-stored || forwarding>bufferBudget || resident>forwarding)
    throw std::runtime_error("shared SRAM allocation exceeded");
  peakTotal=std::max(peakTotal,stored+inbound+forwarding);
  peakForwarding=std::max(peakForwarding,forwarding);
  peakResident=std::max(peakResident,resident);
}
bool Sram::Reserve(Bytes n,bool terminal) {
  if (terminal) {
    if (n>dataCapacity || stored>dataCapacity-n || inbound>dataCapacity-n-stored) return false;
    inbound+=n; peakInbound=std::max(peakInbound,inbound);
  } else {
    if (n>bufferBudget || forwarding>bufferBudget-n) return false;
    forwarding+=n;
  }
  Account(); return true;
}
void Sram::Wake() {
  auto ws=std::move(watchers); watchers.clear();
  for (auto* l:ws) Later(0,[l]{l->Kick();});
}
void Sram::ReleaseForwarding(Bytes n) {
  if (forwarding<n || resident<n) throw std::runtime_error("invalid shared SRAM forwarding release");
  forwarding-=n; resident-=n; Account(); Wake();
}
void Sram::AddStored(Bytes n) {
  if (n>dataCapacity || stored>dataCapacity-n || inbound>dataCapacity-n-stored)
    throw std::runtime_error("retained payload exceeds SRAM data partition");
  stored+=n; peakStored=std::max(peakStored,stored); Account();
}
void Sram::Receive(Pkt p,bool terminal,std::function<void()> ready) {
  // The destination address was reserved before packet
  // transmission. A final packet writes directly to its retained slot.
  Access(p->size,true,[this,p,terminal,ready=std::move(ready)] {
    if (terminal) {
      if (inbound<p->size) throw std::runtime_error("missing destination reservation");
      inbound-=p->size; AddStored(p->size); Wake(); b->Deliver(p);
    } else {
      resident+=p->size; p->transient=true; Account(); ready();
    }
  });
}
void Sram::Access(Bytes n,bool write,std::function<void()> done) {
  jobs.push_back({n,write,std::move(done)}); Kick();
}
void Sram::Kick() {
  if (busy || jobs.empty()) return;
  auto job=std::move(jobs.front()); jobs.pop_front(); busy=true;
  Tick duration=Service(job.bytes,rate); busyFs+=duration;
  if (job.write) writes+=job.bytes; else reads+=job.bytes;
  Later(duration,[this,job=std::move(job)]() mutable {
    busy=false; job.done(); Kick();
  });
}
void Bench::Submit(Pkt p,std::function<void()> accepted) {
  auto& l=GetLink(p->path.at(0),p->path.at(1));
  if (l.Reserve(p->size)) {
    l.Arrive(p); accepted();
  } else l.injectors.emplace_back([this,p,accepted=std::move(accepted)]() mutable {
    Submit(p,std::move(accepted));
  });
}
void Bench::AddFlow(int id,int src,int dst,Bytes n) {
  Flow f; f.id=id; f.src=src; f.dst=dst; f.expected=n; flows.emplace(id,std::move(f)); expectedTotal+=n;
}
void Bench::Deliver(Pkt p) {
  auto& f=flows.at(p->flow);
  if (f.firstWrite<0) f.firstWrite=Now();
  {
    if (p->offset>=f.expected || p->offset%cfg.packet ||
        p->size!=std::min(cfg.packet,f.expected-p->offset) || !f.seenOffsets.insert(p->offset).second)
      throw std::runtime_error("invalid, overlapping or duplicate payload segment");
  }
  f.received+=p->size; receivedTotal+=p->size;
  if (f.received>f.expected) throw std::runtime_error("duplicate payload delivery");
  if (f.received==f.expected) f.finished=Now();
  if (receivedTotal==expectedTotal) { finished=Now(); ns3::Simulator::Stop(); }
}
void Bench::ValidateCapacity() {
  std::vector<Bytes> arrivals(CoreCount,0);
  for (auto& [id,f]:flows) arrivals.at(f.dst)+=f.expected;
  for (size_t i=0;i<arrivals.size();++i)
    if (arrivals[i]>srams[i]->dataCapacity || srams[i]->stored>srams[i]->dataCapacity-arrivals[i])
      throw std::runtime_error("retained source+destination payload exceeds SRAM after reserving forwarding pool; lower tensor size or buffer budget");
}
void Bench::Output() {
  fs::create_directories(out);
  Bytes readTotal=0,writeTotal=0,peakForwarding=0,peakResident=0,peakTotal=0;
  for(auto& s:srams) {
    readTotal+=s->reads;writeTotal+=s->writes;
    peakForwarding=std::max(peakForwarding,s->peakForwarding);
    peakResident=std::max(peakResident,s->peakResident);
    peakTotal=std::max(peakTotal,s->peakTotal);
  }
  std::ofstream summary(fs::path(out)/"summary.json");
  summary<<std::setprecision(17)
    <<"{\n  \"case\": \""<<kind<<"\",\n  \"task_id\": \""<<kind<<"\",\n"
    <<"  \"task_name\": \""<<spec.name<<"\",\n"
    <<"  \"tensor_bytes_parameter\": "<<amount<<",\n"
    <<"  \"total_payload_bytes\": "<<expectedTotal<<",\n"
    <<"  \"received_payload_bytes\": "<<receivedTotal<<",\n"
    <<"  \"completion_time_fs\": "<<finished<<",\n"
    <<"  \"completion_time_us\": "<<static_cast<long double>(finished)/1e9L<<",\n"
    <<"  \"effective_GBps\": "<<static_cast<long double>(expectedTotal)*1e6L/finished<<",\n"
    <<"  \"packet_bytes\": "<<cfg.packet<<",\n"
    <<"  \"forwarding_buffer_bytes_per_core\": "<<cfg.buffer<<",\n"
    <<"  \"sram_capacity_bytes_per_core\": "<<cfg.capacity<<",\n"
    <<"  \"retained_capacity_bytes_per_core\": "<<cfg.capacity-cfg.buffer<<",\n"
    <<"  \"output_queue_limit_packets\": "<<cfg.queuePackets<<",\n"
    <<"  \"output_queue_limit_bytes\": "<<cfg.queuePackets*cfg.packet<<",\n"
    <<"  \"sram_read_bytes_total\": "<<readTotal<<",\n"
    <<"  \"sram_write_bytes_total\": "<<writeTotal<<",\n"
    <<"  \"peak_forwarding_reserved_bytes\": "<<peakForwarding<<",\n"
    <<"  \"peak_forwarding_resident_bytes\": "<<peakResident<<",\n"
    <<"  \"peak_sram_total_reserved_bytes_per_core\": "<<peakTotal<<",\n"
    <<"  \"sram_shared_bytes_per_second\": "<<cfg.sramRate<<",\n"
    <<"  \"core_link_bytes_per_second_per_direction\": "<<cfg.linkRate<<",\n"
    <<"  \"core_hop_latency_ns\": "<<Ns(cfg.hop)<<",\n"
    <<"  \"core_links_undirected\": "<<(MeshWidth-1)*MeshHeight + MeshWidth*(MeshHeight-1)<<",\n"
    <<"  \"completion_definition\": \"last_destination_SRAM_write\",\n"
    <<"  \"switching\": \"packet_store_and_forward\",\n"
    <<"  \"router_buffers_share_endpoint_sram\": true,\n"
    <<"  \"buffer_allocation\": \"fixed_shared_pool_per_core\",\n"
    <<"  \"sram_read_serialization_pipeline\": false\n}\n";
  std::ofstream fc(fs::path(out)/"flows.csv"),ex(fs::path(out)/"flow-completion-exact.csv");
  fc<<"flow,source,destination,expected_bytes,received_bytes,first_ready_ns,first_write_ns,completion_ns\n";
  ex<<std::setprecision(17)<<"flow,source_visual_id,destination_visual_id,completion_fs,completion_us,effective_GBps\n";
  for(auto& [id,f]:flows) {
    fc<<id<<','<<Label(f.src)<<','<<Label(f.dst)<<','<<f.expected<<','<<f.received<<','
      <<Ns(f.firstReady)<<','<<Ns(f.firstWrite)<<','<<Ns(f.finished)<<'\n';
    ex<<id<<','<<spec.paths[id].front()<<','<<spec.paths[id].back()<<','<<f.finished<<','
      <<static_cast<long double>(f.finished)/1e9L<<','<<static_cast<long double>(f.expected)*1e6L/f.finished<<'\n';
  }
  std::ofstream lc(fs::path(out)/"links.csv"),top(fs::path(out)/"topology.csv");
  lc<<"source,destination,src_local_core,dst_local_core,bytes,packets,busy_ns,utilization,peak_reserved_bytes,mean_queue_wait_ns\n";
  top<<"source,destination\n";
  for(auto& [key,l]:links) {
    auto local=[](int n){return(n/MeshWidth%ChipHeight)*ChipWidth+n%MeshWidth%ChipWidth;};
    lc<<Label(l->u)<<','<<Label(l->v)<<','<<local(l->u)<<','<<local(l->v)<<','<<l->bytes<<','<<l->packets<<','
      <<Ns(l->busyFs)<<','<<static_cast<double>(l->busyFs)/finished<<','<<l->peak<<','
      <<(l->packets?Ns(l->waitFs)/l->packets:0)<<'\n';
    top<<Label(l->u)<<','<<Label(l->v)<<'\n';
  }
  std::ofstream sc(fs::path(out)/"sram.csv");
  sc<<"core,read_bytes,write_bytes,shared_busy_ns,peak_retained_bytes,peak_destination_reserved_bytes,forwarding_buffer_budget_bytes,peak_forwarding_reserved_bytes,peak_forwarding_resident_bytes,peak_total_reserved_bytes,data_capacity_bytes,capacity_bytes,final_forwarding_reserved_bytes,final_destination_reserved_bytes,retained_bytes\n";
  for(auto& s:srams)sc<<Label(s->id)<<','<<s->reads<<','<<s->writes<<','<<Ns(s->busyFs)<<','<<s->peakStored<<','<<s->peakInbound<<','
    <<s->bufferBudget<<','<<s->peakForwarding<<','<<s->peakResident<<','<<s->peakTotal<<','<<s->dataCapacity<<','<<s->capacity<<','
    <<s->forwarding<<','<<s->inbound<<','<<s->stored<<'\n';
  std::ofstream rc(fs::path(out)/"routes.csv");
  rc<<"flow,source_visual_id,destination_visual_id,hops,path_visual_ids,path_global_core_ids\n";
  for(auto& [id,path]:routes) {
    rc<<id<<','<<spec.paths[id].front()<<','<<spec.paths[id].back()<<','<<path.size()-1<<',';
    for(size_t i=0;i<path.size();++i)rc<<(i?" ":"")<<spec.paths[id][i];
    rc<<',';
    for(size_t i=0;i<path.size();++i)rc<<(i?" ":"")<<path[i];
    rc<<'\n';
  }
  std::ofstream cfgFile(fs::path(out)/"config.json");
  cfgFile<<"{\"schema\":\"communication_v1\",\"task_id\":\""<<kind<<"\",\"tensor_bytes_per_flow\":"<<amount
    <<",\"packet_bytes\":"<<cfg.packet<<",\"buffer_bytes_per_core\":"<<cfg.buffer<<",\"link_bytes_per_second_per_direction\":"<<cfg.linkRate
    <<",\"fixed_hop_fs\":"<<cfg.hop<<",\"sram_shared_bytes_per_second\":"<<cfg.sramRate
    <<",\"sram_capacity_bytes_per_core\":"<<cfg.capacity<<",\"output_queue_limit_packets\":"<<cfg.queuePackets<<"}\n";
  // Flow spans and binned link utilization use the original measurement convention.
  std::ofstream tr(fs::path(out)/"trace.json");
  tr<<"{\"displayTimeUnit\":\"ns\",\"traceEvents\":[";
  bool comma=false;
  auto sep=[&]{if(comma)tr<<',';comma=true;};
  for(auto& [id,f]:flows) {
    sep();tr<<"{\"name\":\"flow "<<id<<" "<<Label(f.src)<<" to "<<Label(f.dst)
      <<"\",\"ph\":\"X\",\"pid\":1,\"tid\":"<<id<<",\"ts\":0,\"dur\":"<<Ns(f.finished)/1000<<'}';
  }
  int lid=0;
  for(auto& [key,l]:links) {
    if(!l->bytes)continue;
    ++lid;
    for(size_t i=0;i<l->occupancyBins.size();++i) {
      Tick width=std::min(binWidth,finished-static_cast<Tick>(i)*binWidth);
      if(width<=0)break;
      sep();tr<<"{\"name\":\""<<Label(l->u)<<" to "<<Label(l->v)<<" utilization\",\"ph\":\"C\",\"pid\":2,\"tid\":"<<lid
        <<",\"ts\":"<<Ns(static_cast<Tick>(i)*binWidth)/1000<<",\"args\":{\"fraction\":"<<static_cast<double>(l->occupancyBins[i])/width<<"}}";
    }
  }
  tr<<"]}\n";
  std::cout<<kind<<": "<<amount<<" bytes/flow, "<<std::setprecision(12)<<Ns(finished)/1000<<" us\n";
}

int main(int argc,char** argv) {
  try {
    std::map<std::string,std::string> opts;
    const std::set<std::string> allowed{"--case","--bytes","--out"};
    for(int i=1;i<argc;i+=2) {
      if(i+1>=argc || !allowed.contains(argv[i]) || !opts.emplace(argv[i],argv[i+1]).second)
        throw std::runtime_error("usage: --case TE|GA|RA --bytes N --out path");
    }
    Config cfg;
    const auto output=opts.at("--out");
    if(fs::exists(output))throw std::runtime_error("refuse to overwrite an existing output directory");
    ns3::Time::SetResolution(ns3::Time::FS);
    Bench b(cfg,opts.at("--case"),std::stoull(opts.at("--bytes")),output);
    b.Run();ns3::Simulator::Destroy();return 0;
  }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';ns3::Simulator::Destroy();return 1;}
}
