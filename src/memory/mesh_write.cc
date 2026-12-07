
#include "ns3/core-module.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace ns3;
struct Model;
struct Packet { int frame, row, core; uint32_t bytes; };
struct Waiter { Packet packet; std::function<void()> granted; };
struct Port {
    Model* m; int row, pos;
    uint64_t used=0, high=0, transferred=0;
    bool busy=false, cold=true;
    std::deque<Packet> queue;
    std::deque<Waiter> waiting;
    Port(Model* model,int r,int p):m(model),row(r),pos(p){}
    void Request(Packet p,std::function<void()> callback);
    void Grant();
    void Receive(Packet p);
    void TryStart();
    void Transmit(Packet p);
    void Release(uint32_t bytes);
    void LinkFinished(Packet p);
    void WriteFinished(Packet p);
};
struct Source {
    Model* m; int row,core,frame=0; uint64_t sent=0;
    Source(Model* model,int r,int c):m(model),row(r),core(c){}
    void Begin(int f);
    void Read();
    void ReadDone(Packet p);
    void Granted(Packet p);
};
struct Model {
    int n=0,lines=1,frames=1,warmup=0;
    uint64_t bytesPerCore=0,buffer=0,sram=0;
    uint32_t chunk=0;
    double hbmGBps=0,linkGBps=0,sramGBps=0,hopNs=0,coldNs=0;
    int started=0,completed=0,sourceFinished=0;
    bool injectionBusy=false;
    uint64_t creditWaits=0;
    std::vector<std::unique_ptr<Port>> ports;
    std::vector<std::unique_ptr<Source>> sources;
    std::vector<Time> requests,firstArrival,firstWrite,done,injected,coreDone;
    std::vector<uint64_t> received,coreBytes;
    std::vector<bool> firstSeen;
    Port& GetPort(int r,int c){return *ports[r*n+c];}
    Source& GetSource(int r,int c){return *sources[r*n+c];}
    Time Duration(uint64_t bytes,double GBps){return Time::FromInteger(std::llround(bytes/GBps*1e6),Time::FS);}
    void Initialize(){
        if(lines<1||lines>n||(frames!=1&&frames<=warmup+2)||(frames==1&&warmup!=0)||chunk==0||chunk>buffer||2*bytesPerCore+4*buffer>sram)
            throw std::runtime_error("invalid capacity/window parameter");
        requests.resize(frames);firstArrival.resize(frames);firstWrite.resize(frames);
        done.resize(frames);injected.resize(frames);received.resize(frames);firstSeen.resize(frames);
        coreDone.resize(frames*lines*n);coreBytes.resize(frames*lines*n);
        for(int r=0;r<lines;++r)for(int c=0;c<n;++c){
            ports.push_back(std::make_unique<Port>(this,r,c));
            sources.push_back(std::make_unique<Source>(this,r,c));
        }
        TryFrame();
    }
    void TryFrame(){
        if(injectionBusy||started>=frames||started-completed>=2)return;
        int f=started++;injectionBusy=true;sourceFinished=0;requests[f]=Simulator::Now();
        for(auto& source:sources)source->Begin(f);
    }
    void SourceDone(int f){
        if(++sourceFinished==lines*n){
            injected[f]=Simulator::Now();injectionBusy=false;
            Simulator::ScheduleNow(&Model::TryFrame,this);
        }
    }
    void Arrived(Packet p){
        if(!firstSeen[p.frame]){firstSeen[p.frame]=true;firstArrival[p.frame]=Simulator::Now();}
    }
    void Written(Packet p){
        size_t i=(p.frame*lines+p.row)*n+p.core;
        coreBytes[i]+=p.bytes;
        if(coreBytes[i]>bytesPerCore)throw std::runtime_error("duplicate data");
        if(coreBytes[i]==bytesPerCore)coreDone[i]=Simulator::Now();
        if(received[p.frame]==0)firstWrite[p.frame]=Simulator::Now();
        received[p.frame]+=p.bytes;
        if(received[p.frame]==uint64_t(lines)*n*bytesPerCore){
            done[p.frame]=Simulator::Now();++completed;
            Simulator::ScheduleNow(&Model::TryFrame,this);
        }
    }
    void Output(const std::string& path){
        if(completed!=frames)throw std::runtime_error("incomplete writeback");
        uint64_t high=0,hbmHigh=0;
        for(auto& p:ports){
            if(p->used||!p->waiting.empty()||!p->queue.empty())throw std::runtime_error("leaked credits/data");
            high=std::max(high,p->high);if(p->pos==0)hbmHigh=std::max(hbmHigh,p->high);
        }
        for(auto b:coreBytes)if(b!=bytesPerCore)throw std::runtime_error("missing core payload");

        double includingDrain=frames==1?0:(done.back()-done[warmup]).GetSeconds()/(frames-1-warmup);
        double period=frames==1?0:(done[frames-2]-done[warmup]).GetSeconds()/(frames-2-warmup);
        std::ofstream out(path);out<<std::setprecision(12);
        out<<"{\"engine\":\"ns-3.47 custom writeback payload mesh\",\"active_lines\":"<<lines
           <<",\"bytes_per_core\":"<<bytesPerCore<<",\"hbm_GBps\":"<<hbmGBps
           <<",\"cold_start_ns_assumption\":"<<coldNs<<",\"sram_read_GBps_assumption\":"<<sramGBps
           <<",\"sram_bytes\":"<<sram<<",\"chunk_bytes\":"<<chunk<<",\"buffer_bytes\":"<<buffer
           <<",\"received_bytes\":"<<uint64_t(frames)*lines*n*bytesPerCore
           <<",\"max_reserved_bytes\":"<<high<<",\"max_hbm_reserved_bytes\":"<<hbmHigh
           <<",\"credit_wait_requests\":"<<creditWaits<<",\"steady_task_period_us\":";
        if(frames>1)out<<period*1e6;else out<<"null";
        out<<",\"period_including_last_drain_us\":";
        if(frames>1)out<<includingDrain*1e6;else out<<"null";
        out<<",\"steady_payload_TBps\":";
        if(frames>1)out<<uint64_t(lines)*n*bytesPerCore/period/1e12;else out<<"null";
        out<<",\"frames\":[";
        for(int f=0;f<frames;++f){
            out<<(f?",":"")<<"{\"frame\":"<<f<<",\"request_us\":"<<requests[f].GetSeconds()*1e6
               <<",\"first_hbm_arrival_us\":"<<firstArrival[f].GetSeconds()*1e6
               <<",\"first_hbm_write_complete_us\":"<<firstWrite[f].GetSeconds()*1e6
               <<",\"all_sources_injected_us\":"<<injected[f].GetSeconds()*1e6
               <<",\"hbm_last_write_complete_us\":"<<done[f].GetSeconds()*1e6
               <<",\"request_to_last_write_us\":"<<(done[f]-requests[f]).GetSeconds()*1e6
               <<",\"first_hbm_arrival_to_last_write_us\":"<<(done[f]-firstArrival[f]).GetSeconds()*1e6
               <<",\"core_last_write_us\":[";
            for(int r=0;r<lines;++r)for(int c=0;c<n;++c)
                out<<((r||c)?",":"")<<coreDone[(f*lines+r)*n+c].GetSeconds()*1e6;
            out<<"]}";
        }
        out<<"]}";std::cout<<path<<" period_us="<<period*1e6<<"\n";
    }
};
void Port::Request(Packet p,std::function<void()> callback){
    if(used+p.bytes>m->buffer||!waiting.empty())++m->creditWaits;
    waiting.push_back({p,std::move(callback)});Grant();
}
void Port::Grant(){
    while(!waiting.empty()&&used+waiting.front().packet.bytes<=m->buffer){
        Waiter w=std::move(waiting.front());waiting.pop_front();
        used+=w.packet.bytes;high=std::max(high,used);w.granted();
    }
}
void Port::Receive(Packet p){
    if(pos==0)m->Arrived(p);
    queue.push_back(p);TryStart();
}
void Port::TryStart(){
    if(busy||queue.empty())return;
    busy=true;Packet p=queue.front();queue.pop_front();
    if(pos==0){
        Time service=m->Duration(p.bytes,m->hbmGBps);
        if(cold){service+=PicoSeconds(std::llround(m->coldNs*1000));cold=false;}
        Simulator::Schedule(service,&Port::WriteFinished,this,p);
    }else{
        m->GetPort(row,pos-1).Request(p,[this,p](){Transmit(p);});
    }
}
void Port::Transmit(Packet p){
    Time service=m->Duration(p.bytes,m->linkGBps);
    Simulator::Schedule(service,&Port::LinkFinished,this,p);
    Simulator::Schedule(service+PicoSeconds(std::llround(m->hopNs*1000)),
                        &Port::Receive,&m->GetPort(row,pos-1),p);
}
void Port::Release(uint32_t bytes){used-=bytes;Grant();}
void Port::LinkFinished(Packet p){busy=false;Release(p.bytes);TryStart();}
void Port::WriteFinished(Packet p){m->Written(p);busy=false;Release(p.bytes);TryStart();}
void Source::Begin(int f){frame=f;sent=0;Read();}
void Source::Read(){
    uint32_t bytes=std::min<uint64_t>(m->chunk,m->bytesPerCore-sent);
    Packet p{frame,row,core,bytes};
    Simulator::Schedule(m->Duration(bytes,m->sramGBps),&Source::ReadDone,this,p);
}
void Source::ReadDone(Packet p){m->GetPort(row,core).Request(p,[this,p](){Granted(p);});}
void Source::Granted(Packet p){
    m->GetPort(row,core).Receive(p);sent+=p.bytes;
    if(sent==m->bytesPerCore)m->SourceDone(p.frame);
    else Read();
}
int main(int argc,char** argv){
    Time::SetResolution(Time::FS);Model model;std::string output="writeback.json";
    CommandLine cmd;
    cmd.AddValue("output","output",output);cmd.AddValue("lines","lines",model.lines);
    cmd.AddValue("bytesPerCore","bytesPerCore",model.bytesPerCore);
    cmd.AddValue("frames","frames",model.frames);cmd.AddValue("warmup","warmup",model.warmup);
    cmd.AddValue("hbmGBps","hbmGBps",model.hbmGBps);
    cmd.AddValue("coldNs","coldNs",model.coldNs);
    cmd.AddValue("chunk","Transfer chunk size in bytes",model.chunk);
    cmd.AddValue("buffer","Credit buffer capacity in bytes",model.buffer);
    cmd.AddValue("sramBytes","SRAM capacity per core in bytes",model.sram);
    cmd.AddValue("sramGBps","SRAM bandwidth in GB/s",model.sramGBps);
    cmd.AddValue("linkGBps","Link bandwidth in GB/s",model.linkGBps);
    cmd.AddValue("hopNs","Fixed latency per hop in ns",model.hopNs);
    cmd.AddValue("rowCores","Number of cores per row",model.n);
    cmd.Parse(argc,argv); if(model.n < 1) throw std::runtime_error("rowCores must be positive");model.Initialize();Simulator::Run();model.Output(output);Simulator::Destroy();
}
